package lol.mahesh.friday;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.ConnectivityManager;
import android.net.Network;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.speech.RecognitionListener;
import android.speech.RecognizerIntent;
import android.speech.SpeechRecognizer;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.speech.tts.Voice;
import android.text.InputType;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.View;
import android.view.WindowInsets;
import android.view.inputmethod.EditorInfo;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.ImageButton;
import android.widget.LinearLayout;
import android.widget.PopupMenu;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * FRIDAY on the phone: type or speak a request, the laptop's FRIDAY answers
 * over the tailnet, and the reply streams in and is spoken sentence by
 * sentence as it arrives.
 */
public final class MainActivity extends Activity implements FridayLink.Listener {
    static final String ACTION_LISTEN = "lol.mahesh.friday.LISTEN";
    static final String ACTION_WAKE = "lol.mahesh.friday.WAKE";

    private static final FridayLink LINK = new FridayLink();
    private static final int REQUEST_MIC = 1;
    private static final int REQUEST_WAKE = 2;
    // Keep the socket warm this long after the app leaves the screen.
    private static final long IDLE_DISCONNECT_MS = 10 * 60 * 1000;

    private static final int BG = Color.parseColor("#0E1116");
    private static final int SURFACE = Color.parseColor("#1A1F27");
    private static final int USER_BG = Color.parseColor("#1F3A5F");
    private static final int FG = Color.parseColor("#E6EDF3");
    private static final int MUTED = Color.parseColor("#8B949E");
    private static final int ACCENT = Color.parseColor("#4FC3F7");
    private static final int OK = Color.parseColor("#3FB950");
    private static final int WARN = Color.parseColor("#D29922");
    private static final int ERROR = Color.parseColor("#F85149");
    private static final int SHELL_BG = Color.parseColor("#0A0C10");
    // A phone TextView slows down badly past a few hundred kilobytes.
    private static final int SHELL_VIEW_CAP = 200_000;
    // Google's British voices, most natural first. gbc, gba and gbg are female.
    private static final String[] BRITISH_VOICES = {
            "en-gb-x-gbc-local", "en-gb-x-gba-local", "en-gb-x-gbg-local",
            "en-gb-x-gbc-network", "en-gb-x-gba-network", "en-gb-x-gbg-network"};
    private static final String GOOGLE_TTS = "com.google.android.tts";

    private final Handler main = new Handler(Looper.getMainLooper());
    private final Runnable idleStop = LINK::stop;
    private final ArrayDeque<Ask> asks = new ArrayDeque<>();
    private final Map<String, Job> jobs = new HashMap<>();
    private int jobCounter;

    private SharedPreferences prefs;
    private LinearLayout transcript;
    private ScrollView scroll;
    private EditText input;
    private ImageButton mic;
    private TextView linkView;
    private TextView fridayView;
    private CheckBox speakHere;
    private CheckBox speakLaptop;
    private CheckBox shellMode;

    private TextToSpeech tts;
    private boolean ttsReady;
    private int utterance;
    private SpeechRecognizer recognizer;
    private boolean listening;
    // A voice turn opens a conversation: after each reply FRIDAY listens again
    // without the wake word, like the laptop's follow-up window, until you go
    // quiet, say "stop", or leave the app.
    private boolean conversation;
    private boolean visible;
    private boolean laptopHeld;
    // Renewed at every listen, so it outlasts the longest pause between turns.
    private static final int VOICE_HOLD_S = 90;
    private final java.util.Set<String> speaking = new java.util.HashSet<>();
    private boolean listenWhenAllowed;
    private ConnectivityManager.NetworkCallback networkCallback;

    /** One question in flight; replies and deltas arrive in send order. */
    private static final class Ask {
        final TextView reply;
        final TextView meta;
        final StringBuilder text = new StringBuilder();
        final StringBuilder unspoken = new StringBuilder();
        final long sentAt = SystemClock.elapsedRealtime();
        long firstAt;

        Ask(TextView reply, TextView meta) {
            this.reply = reply;
            this.meta = meta;
        }
    }

    /** One shell command running on the laptop. */
    private static final class Job {
        final TextView output;
        final TextView meta;
        final StringBuilder text;
        boolean truncated;

        Job(TextView output, TextView meta, String prompt) {
            this.output = output;
            this.meta = meta;
            this.text = new StringBuilder(prompt);
        }
    }

    // ------------------------------------------------------------------ lifecycle

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        prefs = getSharedPreferences("friday", MODE_PRIVATE);
        setContentView(buildUi());
        // Google's engine has the British voices; without it Android falls
        // back to the default engine.
        tts = new TextToSpeech(this, status -> {
            ttsReady = status == TextToSpeech.SUCCESS;
            if (ttsReady) {
                applyVoice(prefs.getString("voice", ""));
                tts.setOnUtteranceProgressListener(new UtteranceProgressListener() {
                    @Override
                    public void onStart(String id) {
                    }

                    @Override
                    public void onDone(String id) {
                        main.post(() -> utteranceEnded(id));
                    }

                    @Override
                    public void onError(String id) {
                        main.post(() -> utteranceEnded(id));
                    }

                    @Override
                    public void onStop(String id, boolean interrupted) {
                        main.post(() -> utteranceEnded(id));
                    }
                });
            }
        }, GOOGLE_TTS);
        handleIntent(getIntent());
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleIntent(intent);
    }

    @Override
    protected void onStart() {
        super.onStart();
        main.removeCallbacks(idleStop);
        LINK.setListener(this);
        LINK.configure(prefs.getString("host", ""), prefs.getInt("port", 8766), prefs.getString("token", ""));
        LINK.start();
        watchNetwork();
        visible = true;
        if (prefs.getBoolean("wake", false) && !WakeService.isRunning()
                && checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            // A microphone service may only start while the app is on screen.
            WakeService.start(this);
        }
    }

    @Override
    protected void onStop() {
        super.onStop();
        unwatchNetwork();
        visible = false;
        endConversation();
        if (listening && recognizer != null) {
            recognizer.cancel();
            setListening(false);
        }
        turnSettled();
        // Shown over the lock screen only for the wake turn itself.
        setShowWhenLocked(false);
        setTurnScreenOn(false);
        main.postDelayed(idleStop, IDLE_DISCONNECT_MS);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (LINK.listener() == this) {
            LINK.setListener(null);
        }
        if (recognizer != null) {
            recognizer.destroy();
        }
        tts.shutdown();
    }

    /** Provisioning extras (host, port, token) and the listen shortcut. */
    private void handleIntent(Intent intent) {
        if (intent == null) {
            return;
        }
        SharedPreferences.Editor edit = prefs.edit();
        boolean provisioned = false;
        if (intent.hasExtra("host")) {
            edit.putString("host", intent.getStringExtra("host").trim());
            provisioned = true;
        }
        if (intent.hasExtra("port")) {
            edit.putInt("port", parsePort(intent.getStringExtra("port")));
            provisioned = true;
        }
        if (intent.hasExtra("token")) {
            edit.putString("token", intent.getStringExtra("token").trim());
            provisioned = true;
        }
        if (provisioned) {
            edit.apply();
            // Do not keep the token in the intent a recreated activity replays.
            intent.removeExtra("token");
            LINK.configure(prefs.getString("host", ""), prefs.getInt("port", 8766), prefs.getString("token", ""));
        }
        String action = intent.getAction();
        if (ACTION_WAKE.equals(action)) {
            setShowWhenLocked(true);
            setTurnScreenOn(true);
        }
        if (ACTION_WAKE.equals(action) || ACTION_LISTEN.equals(action) || Intent.ACTION_ASSIST.equals(action)
                || Intent.ACTION_VOICE_COMMAND.equals(action)) {
            intent.setAction(Intent.ACTION_MAIN);
            startListening();
        }
    }

    // ------------------------------------------------------------------------ UI

    private View buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(BG);
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            android.graphics.Insets bars = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.ime());
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
            return WindowInsets.CONSUMED;
        });

        LinearLayout header = row();
        header.setPadding(dp(16), dp(10), dp(8), dp(6));
        TextView title = text("FRIDAY", 20, FG);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        LinearLayout status = new LinearLayout(this);
        status.setOrientation(LinearLayout.VERTICAL);
        status.setPadding(dp(12), 0, 0, 0);
        linkView = text("starting", 12, MUTED);
        fridayView = text("", 12, MUTED);
        status.addView(linkView);
        status.addView(fridayView);
        Button more = flatButton("⋮");
        more.setOnClickListener(this::showMenu);
        header.addView(title);
        header.addView(status, new LinearLayout.LayoutParams(0, -2, 1));
        header.addView(more);
        root.addView(header);

        scroll = new ScrollView(this);
        transcript = new LinearLayout(this);
        transcript.setOrientation(LinearLayout.VERTICAL);
        transcript.setPadding(dp(12), dp(4), dp(12), dp(12));
        scroll.addView(transcript);
        root.addView(scroll, new LinearLayout.LayoutParams(-1, 0, 1));

        LinearLayout toggles = row();
        toggles.setPadding(dp(12), 0, dp(12), 0);
        speakHere = toggle("Speak here", prefs.getBoolean("speak_here", true), "speak_here");
        speakLaptop = toggle("Speak on laptop", prefs.getBoolean("speak_laptop", false), "speak_laptop");
        shellMode = toggle("Shell", prefs.getBoolean("shell_mode", false), "shell_mode");
        toggles.addView(speakHere);
        toggles.addView(speakLaptop);
        toggles.addView(shellMode);
        root.addView(toggles);

        LinearLayout bar = row();
        bar.setPadding(dp(12), dp(6), dp(12), dp(12));
        input = new EditText(this);
        input.setHint(idleHint());
        input.setHintTextColor(MUTED);
        input.setTextColor(FG);
        input.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        input.setSingleLine(true);
        input.setImeOptions(EditorInfo.IME_ACTION_SEND);
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_AUTO_CORRECT);
        input.setBackground(rounded(SURFACE, dp(22)));
        input.setPadding(dp(16), dp(10), dp(16), dp(10));
        input.setOnEditorActionListener((v, actionId, event) -> {
            boolean enter = event != null && event.getKeyCode() == KeyEvent.KEYCODE_ENTER
                    && event.getAction() == KeyEvent.ACTION_DOWN;
            if (actionId == EditorInfo.IME_ACTION_SEND || enter) {
                submitTyped();
                return true;
            }
            return false;
        });
        mic = new ImageButton(this);
        mic.setImageResource(R.drawable.ic_mic);
        mic.setContentDescription("Speak");
        mic.setBackground(rounded(ACCENT, dp(28)));
        mic.setOnClickListener(v -> {
            if (listening) {
                endConversation();
                recognizer.stopListening();
            } else {
                startListening();
            }
        });
        LinearLayout.LayoutParams micParams = new LinearLayout.LayoutParams(dp(56), dp(56));
        micParams.leftMargin = dp(10);
        bar.addView(input, new LinearLayout.LayoutParams(0, -2, 1));
        bar.addView(mic, micParams);
        root.addView(bar);
        return root;
    }

    private void showMenu(View anchor) {
        PopupMenu menu = new PopupMenu(this, anchor);
        menu.getMenu().add("Laptop health");
        menu.getMenu().add("Recent turns");
        menu.getMenu().add("Voice");
        menu.getMenu().add(prefs.getBoolean("wake", false) ? "Wake word: turn off" : "Wake word: turn on");
        menu.getMenu().add("Clear screen");
        menu.getMenu().add("Settings");
        menu.setOnMenuItemClickListener(item -> {
            String label = item.getTitle().toString();
            if (label.startsWith("Laptop")) {
                showHealth();
            } else if (label.startsWith("Recent")) {
                showRecent();
            } else if (label.startsWith("Voice")) {
                showVoices();
            } else if (label.startsWith("Wake")) {
                setWake(!prefs.getBoolean("wake", false));
            } else if (label.startsWith("Clear")) {
                transcript.removeAllViews();
            } else {
                showSettings();
            }
            return true;
        });
        menu.show();
    }

    private void showSettings() {
        LinearLayout form = new LinearLayout(this);
        form.setOrientation(LinearLayout.VERTICAL);
        form.setPadding(dp(20), dp(8), dp(20), 0);
        EditText host = field("Laptop tailnet host (IP or MagicDNS name)", prefs.getString("host", ""), false);
        EditText port = field("Port", String.valueOf(prefs.getInt("port", 8766)), false);
        port.setInputType(InputType.TYPE_CLASS_NUMBER);
        EditText token = field("Gateway token", prefs.getString("token", ""), true);
        EditText language = field("Speech language (BCP 47)", language(), false);
        form.addView(host);
        form.addView(port);
        form.addView(token);
        form.addView(language);
        new AlertDialog.Builder(this)
                .setTitle("Connection")
                .setView(form)
                .setPositiveButton("Save", (d, w) -> {
                    prefs.edit()
                            .putString("host", host.getText().toString().trim())
                            .putInt("port", parsePort(port.getText().toString()))
                            .putString("token", token.getText().toString().trim())
                            .putString("language", language.getText().toString().trim())
                            .apply();
                    LINK.configure(prefs.getString("host", ""), prefs.getInt("port", 8766), prefs.getString("token", ""));
                })
                .setNegativeButton("Cancel", null)
                .show();
    }

    private void showHealth() {
        LINK.request("health", null, response -> {
            JSONObject r = response.optJSONObject("result");
            if (!response.optBoolean("ok") || r == null) {
                system(errorOf(response), ERROR);
                return;
            }
            StringBuilder s = new StringBuilder();
            s.append("state ").append(r.optString("state"))
                    .append(" · voice loop ").append(r.optBoolean("voice_loop") ? "up" : "down")
                    .append(" · up ").append(formatDuration(r.optDouble("uptime_s")))
                    .append(" · ").append(r.optInt("turns")).append(" turns");
            JSONObject stack = r.optJSONObject("stack");
            if (stack != null) {
                for (java.util.Iterator<String> it = stack.keys(); it.hasNext(); ) {
                    String key = it.next();
                    s.append("\n").append(key).append(": ").append(stack.optString(key));
                }
            }
            system(s.toString(), MUTED);
        });
    }

    private void showRecent() {
        JSONObject params = new JSONObject();
        try {
            params.put("limit", 10);
        } catch (JSONException e) {
            throw new IllegalStateException(e);
        }
        LINK.request("spans.recent", params, response -> {
            JSONObject r = response.optJSONObject("result");
            if (!response.optBoolean("ok") || r == null) {
                system(errorOf(response), ERROR);
                return;
            }
            JSONArray turns = r.optJSONArray("turns");
            StringBuilder s = new StringBuilder("Recent turns on the laptop");
            for (int i = 0; turns != null && i < turns.length(); i++) {
                JSONObject t = turns.optJSONObject(i);
                s.append("\n\n› ").append(t.optString("transcript"))
                        .append("\n").append(t.optString("reply", t.optString("error")));
            }
            system(s.toString(), MUTED);
        });
    }

    // ---------------------------------------------------------------- asking

    private void submitTyped() {
        String text = input.getText().toString().trim();
        if (text.isEmpty()) {
            return;
        }
        boolean shell = text.startsWith("$ ") || shellMode.isChecked();
        input.setText("");
        if (text.startsWith("$ ")) {
            runShell(text.substring(2).trim());
        } else if (shell) {
            runShell(text);
        } else {
            ask(text);
        }
    }

    // --------------------------------------------------------------- wake word

    private void setWake(boolean on) {
        if (on && checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO,
                    Manifest.permission.POST_NOTIFICATIONS}, REQUEST_WAKE);
            return;
        }
        prefs.edit().putBoolean("wake", on).apply();
        if (on) {
            if (checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
                requestPermissions(new String[]{Manifest.permission.POST_NOTIFICATIONS}, REQUEST_WAKE);
            }
            WakeService.start(this);
            system("Wake word on: say “Friday” or “Hey Friday”.", MUTED);
        } else {
            WakeService.stop(this);
            system("Wake word off.", MUTED);
        }
    }

    /**
     * Runs once nothing is listening, waiting or speaking: listens again while
     * a conversation is open, else hands the microphone back to the wake word.
     */
    private void turnSettled() {
        if (listening || !asks.isEmpty() || !speaking.isEmpty()) {
            return;
        }
        if (conversation && visible) {
            // A short gap so the tail of the reply is not heard as speech.
            main.postDelayed(() -> {
                if (conversation && visible && !listening && asks.isEmpty() && speaking.isEmpty()) {
                    startListening();
                }
            }, 250);
            return;
        }
        holdLaptopVoice(0);
        WakeService.resumeAfterTurn();
    }

    /**
     * Tells the laptop the phone holds the conversation, so its own voice loop
     * drops the same words instead of running them a second time. 0 releases.
     */
    private void holdLaptopVoice(int seconds) {
        if (seconds == 0 && !laptopHeld) {
            return;
        }
        laptopHeld = seconds > 0;
        JSONObject params = new JSONObject();
        try {
            params.put("seconds", seconds);
        } catch (JSONException e) {
            throw new IllegalStateException(e);
        }
        LINK.request("voice.hold", params, null);
    }

    private void endConversation() {
        conversation = false;
    }

    private void utteranceEnded(String id) {
        if (speaking.remove(id)) {
            turnSettled();
        }
    }

    // Said alone, these end the conversation without a request.
    private static final java.util.Set<String> DISMISS = new java.util.HashSet<>(java.util.Arrays.asList(
            "stop", "cancel", "never mind", "nevermind", "nothing", "that's all", "that is all", "no",
            "nope", "no thanks", "goodbye", "bye", "exit", "quit", "stop listening", "go to sleep"));
    // These still reach FRIDAY so she can answer, then the conversation ends.
    private static final java.util.Set<String> THANKS = new java.util.HashSet<>(java.util.Arrays.asList(
            "thanks", "thank you", "thanks friday", "thank you friday", "cheers", "that's it thanks"));

    private static String normalize(String text) {
        return text.toLowerCase(Locale.ROOT).replaceAll("[^a-z' ]", " ").replaceAll("\\s+", " ").trim();
    }

    // ------------------------------------------------------------------- shell

    /** Runs `command` on the laptop in the last working directory. */
    private void runShell(String command) {
        if (command.isEmpty()) {
            return;
        }
        String cwd = prefs.getString("shell_cwd", "");
        String job = "p" + SystemClock.elapsedRealtime() + "-" + (++jobCounter);
        TextView output = text("", 13, FG);
        output.setTypeface(Typeface.MONOSPACE);
        output.setTextIsSelectable(true);
        output.setBackground(rounded(SHELL_BG, dp(10)));
        output.setPadding(dp(12), dp(10), dp(12), dp(10));
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(-1, -2);
        params.topMargin = dp(8);
        transcript.addView(output, params);
        TextView meta = text("running · long-press to stop", 11, MUTED);
        meta.setPadding(dp(6), 0, 0, dp(8));
        transcript.addView(meta);
        Job running = new Job(output, meta, shortPath(cwd) + " $ " + command + "\n");
        output.setText(running.text);
        jobs.put(job, running);
        output.setOnLongClickListener(v -> {
            killJob(job);
            return true;
        });
        scrollDown();

        JSONObject request = new JSONObject();
        try {
            request.put("command", command).put("job", job);
            if (!cwd.isEmpty()) {
                request.put("cwd", cwd);
            }
        } catch (JSONException e) {
            throw new IllegalStateException(e);
        }
        LINK.request("shell", request, response -> {
            if (!response.optBoolean("ok")) {
                jobs.remove(job);
                String error = errorOf(response);
                meta.setText(error);
                meta.setTextColor(ERROR);
                if (error.startsWith("no such directory")) {
                    // The saved directory is gone; the next command starts in ~.
                    prefs.edit().remove("shell_cwd").apply();
                }
            }
        });
    }

    private void killJob(String job) {
        if (!jobs.containsKey(job)) {
            return;
        }
        JSONObject params = new JSONObject();
        try {
            params.put("job", job);
        } catch (JSONException e) {
            throw new IllegalStateException(e);
        }
        LINK.request("shell.kill", params, response -> {
            Job running = jobs.get(job);
            if (running != null) {
                running.meta.setText(response.optBoolean("ok") ? "stopping…" : errorOf(response));
            }
        });
    }

    @Override
    public void onEvent(String name, JSONObject data) {
        if ("agent.done".equals(name)) {
            onAgentDone(data);
            return;
        }
        Job job = jobs.get(data.optString("job"));
        if (job == null) {
            return; // another client's job
        }
        if ("shell.output".equals(name)) {
            if (job.truncated) {
                return;
            }
            job.text.append(data.optString("data"));
            if (job.text.length() > SHELL_VIEW_CAP) {
                job.text.setLength(SHELL_VIEW_CAP);
                job.text.append("\n[more output on the laptop, not shown]");
                job.truncated = true;
            }
            job.output.setText(job.text);
            scrollDown();
        } else if ("shell.exit".equals(name)) {
            jobs.remove(data.optString("job"));
            job.output.setOnLongClickListener(null);
            int code = data.optInt("code", -1);
            String cwd = data.optString("cwd");
            if (!cwd.isEmpty()) {
                prefs.edit().putString("shell_cwd", cwd).apply();
            }
            StringBuilder meta = new StringBuilder();
            meta.append(data.optBoolean("timed_out") ? "timed out" : "exit " + code)
                    .append(" · ").append(formatMs(data.optLong("duration_ms")));
            if (!cwd.isEmpty()) {
                meta.append(" · ").append(shortPath(cwd));
            }
            job.meta.setText(meta);
            job.meta.setTextColor(code == 0 ? MUTED : ERROR);
            scrollDown();
        }
    }

    /** A coding agent FRIDAY started (from here or the laptop) finished. */
    private void onAgentDone(JSONObject data) {
        String line = capitalize(data.optString("agent")) + " finished on " + data.optString("project")
                + ". " + data.optString("summary");
        system(line, ACCENT);
        // Not while listening: the phone would hear its own voice as a request.
        if (speakHere.isChecked() && ttsReady && !listening) {
            String id = "agent-" + (++utterance);
            speaking.add(id);
            tts.speak(line, TextToSpeech.QUEUE_ADD, null, id);
        }
    }

    private static String capitalize(String word) {
        return word.isEmpty() ? word : Character.toUpperCase(word.charAt(0)) + word.substring(1);
    }

    /** Shows the laptop home as ~; the phone does not know its path, so match /home/<user>. */
    private static String shortPath(String path) {
        if (path.isEmpty()) {
            return "~";
        }
        String[] parts = path.split("/", 4);
        if (parts.length >= 3 && parts[1].equals("home")) {
            return parts.length == 4 ? "~/" + parts[3] : "~";
        }
        return path;
    }

    private String idleHint() {
        return prefs.getBoolean("shell_mode", false) ? "Laptop shell command" : "Ask FRIDAY";
    }

    // ------------------------------------------------------------------- voice

    /** Uses the saved voice, else the most natural British one installed. */
    private void applyVoice(String saved) {
        List<Voice> voices = englishVoices();
        Voice chosen = null;
        for (Voice voice : voices) {
            if (voice.getName().equals(saved)) {
                chosen = voice;
            }
        }
        for (int i = 0; chosen == null && i < BRITISH_VOICES.length; i++) {
            for (Voice voice : voices) {
                if (voice.getName().equals(BRITISH_VOICES[i])) {
                    chosen = voice;
                    break;
                }
            }
        }
        for (Voice voice : voices) {
            if (chosen == null && voice.getLocale().getCountry().equals("GB")) {
                chosen = voice;
            }
        }
        if (chosen != null) {
            tts.setVoice(chosen);
        } else {
            tts.setLanguage(Locale.UK);
        }
    }

    /** Installed British, Irish and Australian voices, sorted by name. */
    private List<Voice> englishVoices() {
        List<Voice> result = new ArrayList<>();
        java.util.Set<Voice> all = tts.getVoices();
        if (all == null) {
            return result;
        }
        for (Voice voice : all) {
            Locale locale = voice.getLocale();
            String country = locale.getCountry();
            boolean wanted = locale.getLanguage().equals("en")
                    && (country.equals("GB") || country.equals("IE") || country.equals("AU"));
            if (wanted && !voice.getFeatures().contains(TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED)) {
                result.add(voice);
            }
        }
        Collections.sort(result, (a, b) -> a.getName().compareTo(b.getName()));
        return result;
    }

    private void showVoices() {
        if (!ttsReady) {
            system("The phone's text-to-speech engine is not ready.", WARN);
            return;
        }
        List<Voice> voices = englishVoices();
        if (voices.isEmpty()) {
            system("No British voices installed. Install Speech Services by Google voice data for English (UK).", WARN);
            return;
        }
        String[] names = new String[voices.size()];
        int current = -1;
        Voice active = tts.getVoice();
        for (int i = 0; i < names.length; i++) {
            Voice voice = voices.get(i);
            names[i] = voice.getName() + (voice.isNetworkConnectionRequired() ? " (online)" : "");
            if (active != null && active.getName().equals(voice.getName())) {
                current = i;
            }
        }
        new AlertDialog.Builder(this)
                .setTitle("Phone voice")
                .setSingleChoiceItems(names, current, (dialog, which) -> {
                    Voice voice = voices.get(which);
                    prefs.edit().putString("voice", voice.getName()).apply();
                    tts.setVoice(voice);
                    tts.speak("Hello, boss. FRIDAY here. All systems are running.",
                            TextToSpeech.QUEUE_FLUSH, null, "voice-test");
                })
                .setPositiveButton("Done", null)
                .show();
    }

    private void ask(String text) {
        stopSpeaking();
        bubble(text, true);
        TextView reply = bubble("…", false);
        TextView meta = text("", 11, MUTED);
        meta.setPadding(dp(6), 0, 0, dp(8));
        transcript.addView(meta);
        Ask ask = new Ask(reply, meta);
        asks.addLast(ask);
        scrollDown();
        JSONObject params = new JSONObject();
        try {
            params.put("text", text).put("stream", true).put("speak", speakLaptop.isChecked());
        } catch (JSONException e) {
            throw new IllegalStateException(e);
        }
        LINK.request("ask", params, response -> finish(ask, response));
    }

    @Override
    public void onDelta(String token) {
        Ask ask = asks.peekFirst();
        if (ask == null) {
            return;
        }
        if (ask.firstAt == 0) {
            ask.firstAt = SystemClock.elapsedRealtime();
        }
        ask.text.append(token);
        ask.reply.setText(ask.text);
        if (speakHere.isChecked()) {
            ask.unspoken.append(token);
            speakSentences(ask.unspoken, false);
        }
        scrollDown();
    }

    private void finish(Ask ask, JSONObject response) {
        asks.remove(ask);
        long now = SystemClock.elapsedRealtime();
        JSONObject r = response.optJSONObject("result");
        if (!response.optBoolean("ok") || r == null) {
            ask.reply.setText(errorOf(response));
            ask.reply.setTextColor(ERROR);
            ask.meta.setText(formatMs(now - ask.sentAt));
            // Give the microphone back to the wake word and the laptop.
            conversation = false;
            turnSettled();
            return;
        }
        String reply = r.optString("reply");
        String error = r.optString("error");
        if (ask.text.length() == 0) {
            // Non-streamed paths (reflexes, a server without protocol 2).
            if (!reply.isEmpty()) {
                ask.reply.setText(reply);
                if (speakHere.isChecked()) {
                    ask.unspoken.append(reply);
                }
            } else if (!error.isEmpty()) {
                ask.reply.setText(error);
                ask.reply.setTextColor(ERROR);
            } else {
                String action = r.optString("action");
                ask.reply.setText(action.isEmpty() ? "Done." : "Done: " + action.replace('_', ' '));
            }
        }
        if (speakHere.isChecked()) {
            speakSentences(ask.unspoken, true);
        }
        turnSettled();
        StringBuilder meta = new StringBuilder(r.optString("tier", ""));
        if (ask.firstAt != 0) {
            meta.append(" · first ").append(formatMs(ask.firstAt - ask.sentAt));
        }
        meta.append(" · done ").append(formatMs(now - ask.sentAt));
        ask.meta.setText(meta);
        scrollDown();
    }

    // ------------------------------------------------------------------ speech

    /** Speaks each complete sentence in `buffer`; on `last`, speaks the rest too. */
    private void speakSentences(StringBuilder buffer, boolean last) {
        if (!ttsReady) {
            return;
        }
        int end = -1;
        for (int i = 0; i < buffer.length() - 1; i++) {
            char c = buffer.charAt(i);
            if ((c == '.' || c == '!' || c == '?' || c == '\n') && Character.isWhitespace(buffer.charAt(i + 1))) {
                end = i + 1;
            }
        }
        if (last) {
            end = buffer.length();
        }
        if (end <= 0) {
            return;
        }
        String chunk = buffer.substring(0, end).replaceAll("[*_`#>]", " ").trim();
        buffer.delete(0, end);
        if (!chunk.isEmpty()) {
            String id = "friday-" + (++utterance);
            speaking.add(id);
            tts.speak(chunk, TextToSpeech.QUEUE_ADD, null, id);
        }
    }

    private void stopSpeaking() {
        speaking.clear();
        if (ttsReady) {
            tts.stop();
        }
    }

    private void startListening() {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            listenWhenAllowed = true;
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, REQUEST_MIC);
            return;
        }
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            system("No speech recognition service on this phone.", ERROR);
            return;
        }
        stopSpeaking();
        WakeService.pauseForTurn();
        conversation = true;
        holdLaptopVoice(VOICE_HOLD_S);
        if (recognizer == null) {
            recognizer = SpeechRecognizer.createSpeechRecognizer(this);
            recognizer.setRecognitionListener(new Listener());
        }
        Intent intent = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
                .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
                .putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
                .putExtra(RecognizerIntent.EXTRA_LANGUAGE, language())
                .putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, getPackageName());
        recognizer.startListening(intent);
        setListening(true);
    }

    private void setListening(boolean on) {
        listening = on;
        mic.setContentDescription(on ? "Stop listening" : "Speak");
        mic.setBackground(rounded(on ? ERROR : ACCENT, dp(28)));
        if (!on) {
            mic.setScaleX(1f);
            mic.setScaleY(1f);
        }
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] permissions, int[] results) {
        if (code == REQUEST_WAKE && checkSelfPermission(Manifest.permission.RECORD_AUDIO)
                == PackageManager.PERMISSION_GRANTED && !prefs.getBoolean("wake", false)) {
            setWake(true);
            return;
        }
        if (code == REQUEST_MIC && listenWhenAllowed) {
            listenWhenAllowed = false;
            if (results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED) {
                startListening();
            } else {
                system("Microphone permission denied. Typing still works.", WARN);
            }
        }
    }

    private final class Listener implements RecognitionListener {
        @Override
        public void onReadyForSpeech(Bundle params) {
            input.setHint(shellMode.isChecked() ? "Listening (shell: review, then send)…" : "Listening…");
        }

        @Override
        public void onBeginningOfSpeech() {
        }

        @Override
        public void onRmsChanged(float rms) {
            float scale = 1f + Math.max(0f, Math.min(rms, 10f)) / 40f;
            mic.setScaleX(scale);
            mic.setScaleY(scale);
        }

        @Override
        public void onBufferReceived(byte[] buffer) {
        }

        @Override
        public void onEndOfSpeech() {
            input.setHint(idleHint());
        }

        @Override
        public void onError(int error) {
            setListening(false);
            input.setHint(idleHint());
            if (error != SpeechRecognizer.ERROR_NO_MATCH && error != SpeechRecognizer.ERROR_SPEECH_TIMEOUT
                    && error != SpeechRecognizer.ERROR_CLIENT) {
                system("Speech recognition error " + error, WARN);
            }
            // Silence (or a failure) closes the conversation.
            endConversation();
            turnSettled();
        }

        @Override
        public void onResults(Bundle results) {
            setListening(false);
            input.setHint(idleHint());
            ArrayList<String> heard = results.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
            String text = heard == null || heard.isEmpty() ? "" : heard.get(0).trim();
            if (shellMode.isChecked()) {
                // A misheard word in a shell command can delete things: the
                // transcript waits in the field until you press send.
                input.setText(text);
                input.setSelection(input.getText().length());
                endConversation();
                turnSettled();
                return;
            }
            input.setText("");
            String said = normalize(text);
            if (said.isEmpty() || DISMISS.contains(said)) {
                endConversation();
                if (!said.isEmpty()) {
                    system("Conversation ended.", MUTED);
                }
            } else {
                if (THANKS.contains(said)) {
                    endConversation();
                }
                ask(text);
            }
            turnSettled();
        }

        @Override
        public void onPartialResults(Bundle partial) {
            ArrayList<String> heard = partial.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
            if (heard != null && !heard.isEmpty()) {
                input.setText(heard.get(0));
                input.setSelection(input.getText().length());
            }
        }

        @Override
        public void onEvent(int type, Bundle params) {
        }
    }

    // ------------------------------------------------------------ link events

    @Override
    public void onLink(String state, String detail) {
        int color = "ready".equals(state) ? OK : "connecting".equals(state) ? WARN : ERROR;
        String label;
        switch (state) {
            case "ready":
                label = "● connected to " + detail;
                break;
            case "connecting":
                label = "● connecting to " + detail;
                break;
            case "setup":
                label = "● " + detail;
                break;
            default:
                label = "● " + state + ": " + detail;
        }
        linkView.setText(label);
        linkView.setTextColor(color);
        if (!"ready".equals(state)) {
            fridayView.setText("");
        }
    }

    @Override
    public void onFridayState(String state) {
        fridayView.setText(state.isEmpty() ? "" : "FRIDAY is " + state.toLowerCase(Locale.ROOT));
    }

    // ----------------------------------------------------------------- network

    /** Reconnect at once when the phone moves to another network. */
    private void watchNetwork() {
        ConnectivityManager cm = getSystemService(ConnectivityManager.class);
        if (cm == null || networkCallback != null) {
            return;
        }
        networkCallback = new ConnectivityManager.NetworkCallback() {
            private Network current;

            @Override
            public void onAvailable(Network network) {
                if (current != null && !current.equals(network)) {
                    LINK.reconnectNow();
                }
                current = network;
            }
        };
        cm.registerDefaultNetworkCallback(networkCallback);
    }

    private void unwatchNetwork() {
        ConnectivityManager cm = getSystemService(ConnectivityManager.class);
        if (cm != null && networkCallback != null) {
            cm.unregisterNetworkCallback(networkCallback);
        }
        networkCallback = null;
    }

    // ----------------------------------------------------------------- helpers

    private TextView bubble(String text, boolean user) {
        TextView view = text(text, 16, FG);
        view.setTextIsSelectable(true);
        view.setBackground(rounded(user ? USER_BG : SURFACE, dp(14)));
        view.setPadding(dp(14), dp(10), dp(14), dp(10));
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(-2, -2);
        params.gravity = user ? Gravity.END : Gravity.START;
        params.topMargin = dp(8);
        if (user) {
            params.leftMargin = dp(48);
        } else {
            params.rightMargin = dp(32);
        }
        transcript.addView(view, params);
        return view;
    }

    private void system(String text, int color) {
        TextView view = text(text, 13, color);
        view.setTextIsSelectable(true);
        view.setPadding(dp(6), dp(10), dp(6), dp(4));
        transcript.addView(view);
        scrollDown();
    }

    private void scrollDown() {
        scroll.post(() -> scroll.fullScroll(View.FOCUS_DOWN));
    }

    private TextView text(String value, int sp, int color) {
        TextView view = new TextView(this);
        view.setText(value);
        view.setTextSize(TypedValue.COMPLEX_UNIT_SP, sp);
        view.setTextColor(color);
        return view;
    }

    private LinearLayout row() {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        return row;
    }

    private Button flatButton(String label) {
        Button button = new Button(this);
        button.setText(label);
        button.setTextColor(FG);
        button.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20);
        button.setBackgroundColor(Color.TRANSPARENT);
        return button;
    }

    private CheckBox toggle(String label, boolean checked, String key) {
        CheckBox box = new CheckBox(this);
        box.setText(label);
        box.setTextColor(MUTED);
        box.setChecked(checked);
        box.setButtonTintList(android.content.res.ColorStateList.valueOf(ACCENT));
        box.setOnCheckedChangeListener((b, on) -> {
            prefs.edit().putBoolean(key, on).apply();
            if (!on && "speak_here".equals(key)) {
                stopSpeaking();
            }
            if ("shell_mode".equals(key)) {
                input.setHint(idleHint());
            }
        });
        box.setPadding(0, 0, dp(12), 0);
        return box;
    }

    private EditText field(String hint, String value, boolean secret) {
        EditText field = new EditText(this);
        field.setHint(hint);
        field.setText(value);
        field.setSingleLine(true);
        if (secret) {
            field.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        }
        return field;
    }

    private GradientDrawable rounded(int color, int radius) {
        GradientDrawable shape = new GradientDrawable();
        shape.setColor(color);
        shape.setCornerRadius(radius);
        return shape;
    }

    private int dp(int value) {
        return Math.round(TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, value,
                getResources().getDisplayMetrics()));
    }

    /** The saved recognition language, else the phone's own locale (en-IN here). */
    private String language() {
        String saved = prefs.getString("language", "");
        return saved.isEmpty() ? Locale.getDefault().toLanguageTag() : saved;
    }

    private static int parsePort(String value) {
        try {
            int port = Integer.parseInt(value.trim());
            return port > 0 && port < 65536 ? port : 8766;
        } catch (NumberFormatException e) {
            return 8766;
        }
    }

    private static String errorOf(JSONObject response) {
        JSONObject error = response.optJSONObject("error");
        return error == null ? "No answer from the laptop." : error.optString("message", "failed");
    }

    private static String formatMs(long ms) {
        return ms < 1000 ? ms + " ms" : String.format(Locale.ROOT, "%.1f s", ms / 1000.0);
    }

    private static String formatDuration(double seconds) {
        long s = (long) seconds;
        return s < 3600 ? (s / 60) + " min" : (s / 3600) + " h " + (s % 3600 / 60) + " min";
    }
}
