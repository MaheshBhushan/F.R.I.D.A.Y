package lol.mahesh.friday;

import android.os.Handler;
import android.os.Looper;

import org.json.JSONException;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * One persistent, authenticated socket to the FRIDAY gateway.
 *
 * The socket stays open while the process lives, so a question costs one
 * round trip instead of TCP + upgrade + connect. A reader thread owns the
 * socket and reconnects with a short backoff; sends go through one executor so
 * they keep their order and never touch the network on the main thread. Every
 * callback is delivered on the main thread.
 */
final class FridayLink {
    interface Listener {
        void onLink(String state, String detail);

        void onDelta(String text);

        void onFridayState(String state);

        /** shell.output, shell.exit and agent.done. */
        void onEvent(String name, JSONObject data);
    }

    interface Reply {
        void done(JSONObject response);
    }

    static final String VERSION = "0.1.0";
    private static final int PROTOCOL_MIN = 1;
    private static final int PROTOCOL_MAX = 4;
    private static final int CONNECT_TIMEOUT_MS = 4000;
    // The gateway pings every 20 s, so a silent minute means a dead path.
    private static final int READ_TIMEOUT_MS = 45000;

    private final Handler main = new Handler(Looper.getMainLooper());
    private final ExecutorService sender = Executors.newSingleThreadExecutor();
    private final Map<String, Reply> pending = new ConcurrentHashMap<>();
    private final List<String> queued = new ArrayList<>();

    private volatile Listener listener;
    private volatile String host = "";
    private volatile int port;
    private volatile String token = "";
    private volatile boolean running;
    private volatile Ws socket;
    private boolean ready;
    // Last states delivered on the main thread, replayed to a new activity.
    private String lastLink;
    private String lastDetail = "";
    private String lastFridayState = "";
    private int nextId;
    private Thread thread;

    /** Sets the listener and replays the current state to it (main thread only). */
    void setListener(Listener listener) {
        this.listener = listener;
        if (listener != null && lastLink != null) {
            listener.onLink(lastLink, lastDetail);
            if ("ready".equals(lastLink) && !lastFridayState.isEmpty()) {
                listener.onFridayState(lastFridayState);
            }
        }
    }

    Listener listener() {
        return listener;
    }

    /** Applies new settings, reconnecting only when they changed. */
    void configure(String host, int port, String token) {
        boolean changed = !host.equals(this.host) || port != this.port || !token.equals(this.token);
        this.host = host;
        this.port = port;
        this.token = token;
        if (changed) {
            reconnectNow();
        }
    }

    synchronized void start() {
        if (running) {
            return;
        }
        running = true;
        thread = new Thread(this::run, "friday-link");
        thread.setDaemon(true);
        thread.start();
    }

    synchronized void stop() {
        running = false;
        Ws current = socket;
        if (current != null) {
            current.close();
        }
        if (thread != null) {
            thread.interrupt();
            thread = null;
        }
    }

    boolean isRunning() {
        return running;
    }

    /** Drops the current socket so the reader reconnects at once (network change). */
    void reconnectNow() {
        Ws current = socket;
        if (current != null) {
            current.close();
        }
        Thread t = thread;
        if (t != null) {
            t.interrupt();
        }
    }

    /** Sends now when connected, otherwise as soon as the link is ready. */
    void request(String method, JSONObject params, Reply reply) {
        String frame;
        synchronized (this) {
            String id = "a" + (++nextId);
            try {
                frame = new JSONObject()
                        .put("id", id)
                        .put("method", method)
                        .put("params", params == null ? new JSONObject() : params)
                        .toString();
            } catch (JSONException e) {
                throw new IllegalStateException(e);
            }
            if (reply != null) {
                pending.put(id, reply);
            }
            if (!ready) {
                queued.add(frame);
                return;
            }
        }
        send(frame);
    }

    private void send(String frame) {
        Ws target = socket;
        sender.execute(() -> {
            try {
                if (target != null) {
                    target.sendText(frame);
                }
            } catch (Exception e) {
                target.close();
            }
        });
    }

    private void run() {
        long backoff = 250;
        while (running) {
            Ws ws = new Ws();
            boolean authFailed = false;
            try {
                if (host.isEmpty() || token.isEmpty()) {
                    post(() -> emitLink("setup", "Set host and token in Settings"));
                    sleep(60000);
                    continue; // finally runs; settings changes interrupt the sleep
                }
                post(() -> emitLink("connecting", host + ":" + port));
                socket = ws;
                ws.open(host, port, CONNECT_TIMEOUT_MS, READ_TIMEOUT_MS);
                JSONObject params = new JSONObject()
                        .put("min_protocol", PROTOCOL_MIN)
                        .put("max_protocol", PROTOCOL_MAX)
                        .put("auth", new JSONObject().put("token", token))
                        .put("client", new JSONObject().put("name", "friday-android").put("version", VERSION));
                ws.sendText(new JSONObject().put("id", "connect").put("method", "connect").put("params", params).toString());
                JSONObject hello = awaitConnect(ws);
                if (!hello.optBoolean("ok")) {
                    JSONObject error = hello.optJSONObject("error");
                    String code = error == null ? "" : error.optString("code");
                    String message = error == null ? "refused" : error.optString("message");
                    authFailed = "unauthorized".equals(code) || "rate_limited".equals(code);
                    post(() -> emitLink("refused", message));
                    throw new RefusedException();
                }
                String fridayState = hello.optJSONObject("result").optString("state");
                List<String> flush;
                synchronized (this) {
                    ready = true;
                    flush = new ArrayList<>(queued);
                    queued.clear();
                }
                backoff = 250;
                post(() -> {
                    emitLink("ready", host);
                    lastFridayState = fridayState;
                    Listener l = listener;
                    if (l != null) {
                        l.onFridayState(fridayState);
                    }
                });
                for (String frame : flush) {
                    send(frame);
                }
                for (String raw = ws.receive(); raw != null; raw = ws.receive()) {
                    dispatch(new JSONObject(raw));
                }
                post(() -> emitLink("offline", "gateway closed the connection"));
            } catch (RefusedException e) {
                // Already reported; fall through to the backoff below.
            } catch (Exception e) {
                String detail = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
                if (running) {
                    post(() -> emitLink("offline", detail));
                }
            } finally {
                synchronized (this) {
                    ready = false;
                }
                socket = null;
                ws.close();
                failPending();
            }
            if (!running) {
                break;
            }
            sleep(authFailed ? 15000 : backoff);
            backoff = Math.min(backoff * 2, 4000);
        }
    }

    /** Reads until the connect reply, handing any early event to dispatch. */
    private JSONObject awaitConnect(Ws ws) throws Exception {
        for (String raw = ws.receive(); raw != null; raw = ws.receive()) {
            JSONObject frame = new JSONObject(raw);
            if ("connect".equals(frame.optString("id"))) {
                return frame;
            }
            if (frame.has("event")) {
                dispatch(frame);
            }
        }
        throw new java.io.EOFException("closed during connect");
    }

    private void dispatch(JSONObject frame) {
        if (frame.has("event")) {
            String name = frame.optString("event");
            JSONObject data = frame.optJSONObject("data");
            if (data == null) {
                return;
            }
            if ("ask.delta".equals(name)) {
                String text = data.optString("text");
                post(() -> {
                    Listener l = listener;
                    if (l != null) {
                        l.onDelta(text);
                    }
                });
            } else if (name.startsWith("shell.") || "agent.done".equals(name)) {
                post(() -> {
                    Listener l = listener;
                    if (l != null) {
                        l.onEvent(name, data);
                    }
                });
            } else if ("state.changed".equals(name)) {
                String state = data.optString("state");
                post(() -> {
                    lastFridayState = state;
                    Listener l = listener;
                    if (l != null) {
                        l.onFridayState(state);
                    }
                });
            }
            return;
        }
        Reply reply = pending.remove(frame.optString("id"));
        if (reply != null) {
            post(() -> reply.done(frame));
        }
    }

    private void failPending() {
        JSONObject failure;
        try {
            failure = new JSONObject().put("ok", false).put("error",
                    new JSONObject().put("code", "disconnected").put("message", "connection to the laptop dropped"));
        } catch (JSONException e) {
            throw new IllegalStateException(e);
        }
        // Queued frames were never sent and keep their replies; sent ones are lost.
        List<String> waiting;
        synchronized (this) {
            waiting = new ArrayList<>();
            for (String frame : queued) {
                try {
                    waiting.add(new JSONObject(frame).optString("id"));
                } catch (JSONException ignored) {
                    // Our own frames always parse.
                }
            }
        }
        for (Map.Entry<String, Reply> entry : pending.entrySet()) {
            if (!waiting.contains(entry.getKey()) && pending.remove(entry.getKey()) != null) {
                Reply reply = entry.getValue();
                post(() -> reply.done(failure));
            }
        }
    }

    private static final class RefusedException extends Exception {
    }

    private void emitLink(String state, String detail) {
        lastLink = state;
        lastDetail = detail;
        Listener l = listener;
        if (l != null) {
            l.onLink(state, detail);
        }
    }

    private void post(Runnable r) {
        main.post(r);
    }

    private static void sleep(long ms) {
        try {
            Thread.sleep(ms);
        } catch (InterruptedException ignored) {
            // Woken early on purpose: settings or the network changed.
        }
    }
}
