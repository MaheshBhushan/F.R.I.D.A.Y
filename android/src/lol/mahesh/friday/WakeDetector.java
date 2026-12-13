package lol.mahesh.friday;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * The laptop's wake word detector on the phone: openWakeWord 0.6's streaming
 * pipeline (melspectrogram -> speech embedding -> wake model) with its Silero
 * VAD gate, then FRIDAY's own rule of N consecutive frames over threshold
 * (src/friday/voice/wake.py). Same models and thresholds as the laptop, so a
 * score here means what it means there.
 */
final class WakeDetector implements AutoCloseable {
    static final int SAMPLE_RATE = 16000;
    static final int CHUNK = 1280; // 80 ms, openWakeWord's frame

    private static final int MEL_BINS = 32;
    private static final int WINDOW = 76;
    private static final int EMBEDDING = 96;
    private static final int MEL_HISTORY = 480; // 160 * 3 samples of context
    private static final int MEL_MAX = 10 * 97;
    private static final int FEATURE_MAX = 120;
    private static final int VAD_FRAME = 640;
    private static final int VAD_MAX = 125;
    // Verdicts are ignored this many chunks after a (re)start: the window
    // still holds the discontinuity of the stream opening.
    private static final int WARMUP = 15;

    private final OrtEnvironment env;
    private final OrtSession mel;
    private final OrtSession embedding;
    private final OrtSession vad;
    private final String[] names;
    private final OrtSession[] models;
    private final int[] modelFrames;
    private final float[] thresholds;
    private final int minHits;
    private final float vadThreshold;

    private final short[] history = new short[MEL_HISTORY];
    private int historyLength;
    private final List<float[]> melBuffer = new ArrayList<>();
    private final List<float[]> features = new ArrayList<>();
    private final List<Float> vadScores = new ArrayList<>();
    private final int[] predictions;
    private final float[] scores;
    private float[][] vadH = new float[2][64];
    private float[][] vadC = new float[2][64];
    private int fed;
    private int hits;

    WakeDetector(OrtEnvironment env, byte[] melModel, byte[] embeddingModel, byte[] vadModel,
                 String[] names, byte[][] wakeModels, float[] thresholds, int minHits,
                 float vadThreshold) throws OrtException {
        this.env = env;
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setIntraOpNumThreads(1);
        options.setInterOpNumThreads(1);
        mel = env.createSession(melModel, options);
        embedding = env.createSession(embeddingModel, options);
        vad = vadThreshold > 0 ? env.createSession(vadModel, options) : null;
        this.names = names.clone();
        models = new OrtSession[wakeModels.length];
        modelFrames = new int[wakeModels.length];
        for (int i = 0; i < wakeModels.length; i++) {
            models[i] = env.createSession(wakeModels[i], options);
            long[] shape = ((ai.onnxruntime.TensorInfo) models[i].getInputInfo().values()
                    .iterator().next().getInfo()).getShape();
            modelFrames[i] = (int) shape[1];
        }
        this.thresholds = thresholds.clone();
        this.minHits = minHits;
        this.vadThreshold = vadThreshold;
        predictions = new int[names.length];
        scores = new float[names.length];
        reset();
    }

    /** Clears all state, as openWakeWord's reset plus FRIDAY's warmup. */
    void reset() throws OrtException {
        historyLength = 0;
        melBuffer.clear();
        for (int i = 0; i < WINDOW; i++) {
            float[] ones = new float[MEL_BINS];
            java.util.Arrays.fill(ones, 1f);
            melBuffer.add(ones);
        }
        features.clear();
        // openWakeWord seeds the feature window with 4 s of noise embeddings.
        Random random = new Random(1);
        short[] noise = new short[SAMPLE_RATE * 4];
        for (int i = 0; i < noise.length; i++) {
            noise[i] = (short) (random.nextInt(2000) - 1000);
        }
        List<float[]> noiseMel = melspectrogram(noise, noise.length);
        for (int i = 0; i + WINDOW <= noiseMel.size(); i += 8) {
            features.add(embed(noiseMel, i));
        }
        vadScores.clear();
        vadH = new float[2][64];
        vadC = new float[2][64];
        java.util.Arrays.fill(predictions, 0);
        java.util.Arrays.fill(scores, 0f);
        fed = 0;
        hits = 0;
    }

    /** Feeds one 1280-sample chunk. Returns the model that fired, else null. */
    String feed(short[] chunk) throws OrtException {
        if (chunk.length != CHUNK) {
            throw new IllegalArgumentException("chunk must be " + CHUNK + " samples");
        }
        // Melspectrogram of the chunk plus up to 480 samples before it.
        short[] input = new short[historyLength + CHUNK];
        System.arraycopy(history, MEL_HISTORY - historyLength, input, 0, historyLength);
        System.arraycopy(chunk, 0, input, historyLength, CHUNK);
        System.arraycopy(chunk, CHUNK - MEL_HISTORY, history, 0, MEL_HISTORY);
        historyLength = MEL_HISTORY;
        melBuffer.addAll(melspectrogram(input, input.length));
        trim(melBuffer, MEL_MAX);
        features.add(embed(melBuffer, melBuffer.size() - WINDOW));
        trim(features, FEATURE_MAX);

        for (int m = 0; m < models.length; m++) {
            float score = predict(m);
            // openWakeWord zeroes the first 5 predictions of a model.
            scores[m] = predictions[m] < 5 ? 0f : score;
            predictions[m]++;
        }
        if (vad != null) {
            float sum = 0f;
            for (int offset = 0; offset < CHUNK; offset += VAD_FRAME) {
                sum += vadFrame(chunk, offset);
            }
            vadScores.add(sum / (CHUNK / VAD_FRAME));
            trim(vadScores, VAD_MAX);
            // Max VAD over the 3 frames 0.32-0.56 s before this one.
            float voice = 0f;
            int n = vadScores.size();
            for (int i = Math.max(0, n - 7); i < Math.max(0, n - 4); i++) {
                voice = Math.max(voice, vadScores.get(i));
            }
            if (voice < vadThreshold) {
                java.util.Arrays.fill(scores, 0f);
            }
        }

        fed++;
        if (fed <= WARMUP) {
            return null;
        }
        int best = 0;
        for (int m = 1; m < models.length; m++) {
            if (scores[m] / thresholds[m] > scores[best] / thresholds[best]) {
                best = m;
            }
        }
        if (scores[best] < thresholds[best]) {
            hits = 0;
            return null;
        }
        if (++hits < minHits) {
            return null;
        }
        hits = 0;
        return names[best];
    }

    /** Latest gated score of each model, for diagnostics. */
    float score(int model) {
        return scores[model];
    }

    String name(int model) {
        return names[model];
    }

    int modelCount() {
        return names.length;
    }

    private List<float[]> melspectrogram(short[] samples, int length) throws OrtException {
        float[] audio = new float[length];
        for (int i = 0; i < length; i++) {
            audio[i] = samples[i];
        }
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(audio), new long[]{1, length});
             OrtSession.Result result = mel.run(Collections.singletonMap(mel.getInputNames().iterator().next(), tensor))) {
            OnnxTensor out = (OnnxTensor) result.get(0);
            FloatBuffer data = out.getFloatBuffer();
            int frames = data.remaining() / MEL_BINS;
            List<float[]> rows = new ArrayList<>(frames);
            for (int f = 0; f < frames; f++) {
                float[] row = new float[MEL_BINS];
                for (int b = 0; b < MEL_BINS; b++) {
                    row[b] = data.get() / 10f + 2f;
                }
                rows.add(row);
            }
            return rows;
        }
    }

    private float[] embed(List<float[]> melRows, int start) throws OrtException {
        float[] window = new float[WINDOW * MEL_BINS];
        for (int r = 0; r < WINDOW; r++) {
            System.arraycopy(melRows.get(start + r), 0, window, r * MEL_BINS, MEL_BINS);
        }
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(window), new long[]{1, WINDOW, MEL_BINS, 1});
             OrtSession.Result result = embedding.run(
                     Collections.singletonMap(embedding.getInputNames().iterator().next(), tensor))) {
            FloatBuffer data = ((OnnxTensor) result.get(0)).getFloatBuffer();
            float[] feature = new float[EMBEDDING];
            data.get(feature);
            return feature;
        }
    }

    private float predict(int m) throws OrtException {
        int frames = modelFrames[m];
        float[] input = new float[frames * EMBEDDING];
        int first = features.size() - frames;
        for (int f = 0; f < frames; f++) {
            System.arraycopy(features.get(first + f), 0, input, f * EMBEDDING, EMBEDDING);
        }
        OrtSession session = models[m];
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(input), new long[]{1, frames, EMBEDDING});
             OrtSession.Result result = session.run(
                     Collections.singletonMap(session.getInputNames().iterator().next(), tensor))) {
            return ((OnnxTensor) result.get(0)).getFloatBuffer().get(0);
        }
    }

    private float vadFrame(short[] chunk, int offset) throws OrtException {
        float[] audio = new float[VAD_FRAME];
        for (int i = 0; i < VAD_FRAME; i++) {
            audio[i] = chunk[offset + i] / 32767f;
        }
        Map<String, OnnxTensor> inputs = new HashMap<>();
        try {
            inputs.put("input", OnnxTensor.createTensor(env, FloatBuffer.wrap(audio), new long[]{1, VAD_FRAME}));
            inputs.put("sr", OnnxTensor.createTensor(env, (long) SAMPLE_RATE));
            // Silero's recurrent state, shape [2, batch=1, 64].
            inputs.put("h", OnnxTensor.createTensor(env, new float[][][]{{vadH[0]}, {vadH[1]}}));
            inputs.put("c", OnnxTensor.createTensor(env, new float[][][]{{vadC[0]}, {vadC[1]}}));
            try (OrtSession.Result result = vad.run(inputs)) {
                float voice = ((OnnxTensor) result.get(0)).getFloatBuffer().get(0);
                vadH = squeeze((float[][][]) result.get(1).getValue());
                vadC = squeeze((float[][][]) result.get(2).getValue());
                return voice;
            }
        } finally {
            for (OnnxTensor tensor : inputs.values()) {
                tensor.close();
            }
        }
    }

    private static float[][] squeeze(float[][][] state) {
        return new float[][]{state[0][0], state[1][0]};
    }

    private static <T> void trim(List<T> list, int max) {
        if (list.size() > max) {
            list.subList(0, list.size() - max).clear();
        }
    }

    @Override
    public void close() throws OrtException {
        mel.close();
        embedding.close();
        if (vad != null) {
            vad.close();
        }
        for (OrtSession session : models) {
            session.close();
        }
    }
}
