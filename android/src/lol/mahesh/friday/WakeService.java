package lol.mahesh.friday;

import android.annotation.SuppressLint;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.SystemClock;
import android.provider.Settings;
import android.util.Log;

import ai.onnxruntime.OrtEnvironment;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;

/**
 * Listens for "Friday" / "Hey Friday" with the laptop's wake models and opens
 * FRIDAY listening when it hears one.
 *
 * The microphone is released for the turn itself (the speech recognizer needs
 * it, and FRIDAY's own voice must not wake her) and taken back when the
 * activity reports the turn over, or after a safety timeout.
 */
public final class WakeService extends Service {
    static final String ACTION_START = "lol.mahesh.friday.WAKE_START";
    static final String ACTION_STOP = "lol.mahesh.friday.WAKE_STOP";
    private static final String TAG = "FridayWake";
    private static final String CHANNEL_LISTEN = "wake";
    private static final String CHANNEL_HEARD = "heard";
    private static final int NOTIFICATION_LISTEN = 1;
    private static final int NOTIFICATION_HEARD = 2;
    // Laptop values (~/.friday/env): FRIDAY_WAKE_THRESHOLD=friday=0.9,hey_friday=0.7,
    // FRIDAY_WAKE_HITS=3, FRIDAY_WAKE_VAD=0.2.
    private static final String[] MODELS = {"friday", "hey_friday"};
    private static final float[] THRESHOLDS = {0.9f, 0.7f};
    private static final int MIN_HITS = 3;
    private static final float VAD_THRESHOLD = 0.2f;
    // A turn that never reports back must not leave the wake word off.
    private static final long PAUSE_LIMIT_MS = 180_000;

    @SuppressLint("StaticFieldLeak")
    private static WakeService instance;

    private final Handler main = new Handler(Looper.getMainLooper());
    private final Runnable resumeTimeout = this::resume;
    private final Object lock = new Object();
    private volatile boolean running;
    private boolean paused;
    private Thread worker;

    static boolean isRunning() {
        return instance != null && instance.running;
    }

    /** Releases the microphone for a turn (main thread). */
    static void pauseForTurn() {
        WakeService service = instance;
        if (service != null) {
            service.pause();
        }
    }

    /** Takes the microphone back after a turn (main thread). */
    static void resumeAfterTurn() {
        WakeService service = instance;
        if (service != null) {
            service.resume();
        }
    }

    static void start(Context context) {
        context.startForegroundService(new Intent(context, WakeService.class).setAction(ACTION_START));
    }

    static void stop(Context context) {
        context.startService(new Intent(context, WakeService.class).setAction(ACTION_STOP));
    }

    @Override
    public void onCreate() {
        super.onCreate();
        instance = this;
        NotificationManager nm = getSystemService(NotificationManager.class);
        nm.createNotificationChannel(new NotificationChannel(CHANNEL_LISTEN, "Wake word",
                NotificationManager.IMPORTANCE_MIN));
        nm.createNotificationChannel(new NotificationChannel(CHANNEL_HEARD, "Heard “Friday”",
                NotificationManager.IMPORTANCE_HIGH));
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && ACTION_STOP.equals(intent.getAction())) {
            stopSelf();
            return START_NOT_STICKY;
        }
        startForeground(NOTIFICATION_LISTEN, listeningNotification(),
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE);
        if (!running) {
            running = true;
            worker = new Thread(this::listen, "friday-wake");
            worker.start();
        }
        return START_STICKY;
    }

    @Override
    public void onDestroy() {
        running = false;
        synchronized (lock) {
            lock.notifyAll();
        }
        if (worker != null) {
            worker.interrupt();
        }
        main.removeCallbacks(resumeTimeout);
        instance = null;
        super.onDestroy();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    private void pause() {
        synchronized (lock) {
            paused = true;
        }
        Log.i(TAG, "paused for a turn");
        main.removeCallbacks(resumeTimeout);
        main.postDelayed(resumeTimeout, PAUSE_LIMIT_MS);
    }

    private void resume() {
        main.removeCallbacks(resumeTimeout);
        synchronized (lock) {
            if (paused) {
                Log.i(TAG, "listening for the wake word again");
            }
            paused = false;
            lock.notifyAll();
        }
    }

    @SuppressLint("MissingPermission") // checked by the activity before start
    private void listen() {
        WakeDetector detector;
        try {
            detector = loadDetector();
        } catch (Exception e) {
            Log.e(TAG, "could not load the wake models", e);
            running = false;
            main.post(this::stopSelf);
            return;
        }
        short[] chunk = new short[WakeDetector.CHUNK];
        try {
            while (running) {
                synchronized (lock) {
                    while (paused && running) {
                        lock.wait();
                    }
                }
                if (!running) {
                    break;
                }
                detector.reset();
                AudioRecord recorder = new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION,
                        WakeDetector.SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
                        Math.max(AudioRecord.getMinBufferSize(WakeDetector.SAMPLE_RATE,
                                AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT), WakeDetector.CHUNK * 8));
                String heard = null;
                long busyNs = 0;
                int frames = 0;
                try {
                    recorder.startRecording();
                    while (running && heard == null && !isPaused()) {
                        int offset = 0;
                        while (offset < chunk.length) {
                            int n = recorder.read(chunk, offset, chunk.length - offset);
                            if (n < 0) {
                                throw new IOException("AudioRecord.read " + n);
                            }
                            offset += n;
                        }
                        long t0 = SystemClock.elapsedRealtimeNanos();
                        heard = detector.feed(chunk);
                        busyNs += SystemClock.elapsedRealtimeNanos() - t0;
                        if (++frames % 750 == 0) {
                            // Once a minute: the share of each 80 ms frame spent on inference.
                            Log.i(TAG, String.format("inference %.1f ms per 80 ms frame",
                                    busyNs / 1e6 / 750));
                            busyNs = 0;
                        }
                        for (int m = 0; m < detector.modelCount(); m++) {
                            if (detector.score(m) >= 0.1f) {
                                Log.d(TAG, "score " + detector.name(m) + "=" + detector.score(m));
                            }
                        }
                    }
                } finally {
                    recorder.stop();
                    recorder.release();
                }
                if (heard != null) {
                    Log.i(TAG, "wake: " + heard);
                    synchronized (lock) {
                        paused = true;
                    }
                    String model = heard;
                    main.post(() -> onWake(model));
                }
            }
        } catch (InterruptedException ignored) {
            // Service stopping.
        } catch (Exception e) {
            Log.e(TAG, "wake loop failed", e);
            main.post(this::stopSelf);
        } finally {
            try {
                detector.close();
            } catch (Exception ignored) {
                // Closing on the way out.
            }
        }
    }

    private boolean isPaused() {
        synchronized (lock) {
            return paused;
        }
    }

    private void onWake(String model) {
        main.removeCallbacks(resumeTimeout);
        main.postDelayed(resumeTimeout, PAUSE_LIMIT_MS);
        Intent open = new Intent(this, MainActivity.class)
                .setAction(MainActivity.ACTION_WAKE)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        if (Settings.canDrawOverlays(this)) {
            // "Display over other apps" lets a service open an activity.
            startActivity(open);
            return;
        }
        PendingIntent tap = PendingIntent.getActivity(this, 0, open,
                PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
        Notification heard = new Notification.Builder(this, CHANNEL_HEARD)
                .setSmallIcon(R.drawable.ic_mic)
                .setContentTitle("FRIDAY heard you")
                .setContentText("Tap to talk")
                .setContentIntent(tap)
                .setFullScreenIntent(tap, true)
                .setAutoCancel(true)
                .setTimeoutAfter(15_000)
                .build();
        getSystemService(NotificationManager.class).notify(NOTIFICATION_HEARD, heard);
        // Nobody may tap it; take the microphone back soon.
        main.removeCallbacks(resumeTimeout);
        main.postDelayed(resumeTimeout, 15_000);
    }

    private Notification listeningNotification() {
        PendingIntent open = PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class),
                PendingIntent.FLAG_IMMUTABLE);
        return new Notification.Builder(this, CHANNEL_LISTEN)
                .setSmallIcon(R.drawable.ic_mic)
                .setContentTitle("Listening for “Friday”")
                .setContentIntent(open)
                .setOngoing(true)
                .build();
    }

    private WakeDetector loadDetector() throws Exception {
        byte[][] wake = new byte[MODELS.length][];
        for (int i = 0; i < MODELS.length; i++) {
            wake[i] = asset("wake/" + MODELS[i] + ".onnx");
        }
        return new WakeDetector(OrtEnvironment.getEnvironment(), asset("wake/melspectrogram.onnx"),
                asset("wake/embedding_model.onnx"), asset("wake/silero_vad.onnx"),
                MODELS, wake, THRESHOLDS, MIN_HITS, VAD_THRESHOLD);
    }

    private byte[] asset(String name) throws IOException {
        try (InputStream in = getAssets().open(name)) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] buffer = new byte[64 * 1024];
            for (int n = in.read(buffer); n > 0; n = in.read(buffer)) {
                out.write(buffer, 0, n);
            }
            return out.toByteArray();
        }
    }
}
