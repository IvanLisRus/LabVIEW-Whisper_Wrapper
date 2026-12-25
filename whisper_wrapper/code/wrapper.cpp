#include "wrapper.h"
#include "whisper.h"

#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr int kSampleRate = 16000;

struct Session {
    whisper_context* ctx = nullptr;
    std::mutex mtx;
    std::string last_error;
    std::string initial_prompt;

    // Настройки Silero VAD
    bool vad_enabled = false;
    std::string vad_model_path;
    whisper_vad_params vad_params = whisper_vad_default_params();

    // Накопительный буфер для потокового режима
    std::vector<float> stream_buffer;
};

void SilentLogCallback(ggml_log_level, const char*, void*) {
    // Подавляем вывод логов в консоль/stderr при работе внутри LabVIEW
}

int32_t CopyStringToBuffer(const std::string& src, char* out_buf, int32_t buf_size, int32_t* out_required_size) {
    const int32_t req = static_cast<int32_t>(src.size()) + 1;
    if (out_required_size) {
        *out_required_size = req;
    }
    if (!out_buf || buf_size <= 0) {
        return WHISPER_WRAP_ERR_BUF_SMALL;
    }
    if (buf_size < req) {
        std::memcpy(out_buf, src.c_str(), static_cast<size_t>(buf_size - 1));
        out_buf[buf_size - 1] = '\0';
        return WHISPER_WRAP_ERR_BUF_SMALL;
    }
    std::memcpy(out_buf, src.c_str(), static_cast<size_t>(req));
    return WHISPER_WRAP_OK;
}

int32_t RunInferenceInternal(
    Session* sess,
    const float* samples,
    int32_t n_samples,
    const char* language,
    int32_t n_threads,
    int32_t translate,
    int32_t no_context,
    int32_t* out_num_segments
) {
    whisper_full_params wparams = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    wparams.print_realtime   = false;
    wparams.print_progress   = false;
    wparams.print_timestamps = false;
    wparams.print_special    = false;
    wparams.translate        = (translate != 0);
    wparams.no_context       = (no_context != 0);
    wparams.language         = (language && std::strlen(language) > 0) ? language : "auto";
    wparams.n_threads        = (n_threads > 0) ? n_threads : 4;

    if (!sess->initial_prompt.empty()) {
        wparams.initial_prompt = sess->initial_prompt.c_str();
    }

    if (sess->vad_enabled && !sess->vad_model_path.empty()) {
        wparams.vad            = true;
        wparams.vad_model_path = sess->vad_model_path.c_str();
        wparams.vad_params     = sess->vad_params;
    } else {
        wparams.vad = false;
    }

    if (whisper_full(sess->ctx, wparams, samples, n_samples) != 0) {
        sess->last_error = "whisper_full inference failed";
        return WHISPER_WRAP_ERR_INFERENCE;
    }

    if (out_num_segments) {
        *out_num_segments = whisper_full_n_segments(sess->ctx);
    }
    return WHISPER_WRAP_OK;
}

} // namespace

int32_t Whisper_CreateSession(const char* model_path, uint64_t* out_session) {
    if (!model_path || !out_session) {
        return WHISPER_WRAP_ERR_NULL_PTR;
    }
    *out_session = 0;

    whisper_log_set(SilentLogCallback, nullptr);

    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;

    whisper_context* ctx = whisper_init_from_file_with_params(model_path, cparams);
    if (!ctx) {
        return WHISPER_WRAP_ERR_LOAD_MODEL;
    }

    Session* sess = new Session();
    sess->ctx = ctx;
    *out_session = reinterpret_cast<uint64_t>(sess);
    return WHISPER_WRAP_OK;
}

void Whisper_DestroySession(uint64_t session) {
    if (session == 0) return;
    Session* sess = reinterpret_cast<Session*>(session);
    {
        std::lock_guard<std::mutex> lock(sess->mtx);
        if (sess->ctx) {
            whisper_free(sess->ctx);
            sess->ctx = nullptr;
        }
    }
    delete sess;
}

int32_t Whisper_GetSupportedLanguages(
    uint64_t session,
    char*    out_buf,
    int32_t  buf_size,
    int32_t* out_required_size
) {
    if (session == 0) return WHISPER_WRAP_ERR_NULL_PTR;
    Session* sess = reinterpret_cast<Session*>(session);
    std::lock_guard<std::mutex> lock(sess->mtx);

    const int is_multi = whisper_is_multilingual(sess->ctx);
    std::string langs;

    if (is_multi == 0) {
        langs = "en";
    } else {
        const int max_id = whisper_lang_max_id();
        for (int id = 0; id <= max_id; ++id) {
            const char* code = whisper_lang_str(id);
            if (code) {
                if (!langs.empty()) langs += ",";
                langs += code;
            }
        }
    }

    int32_t res = CopyStringToBuffer(langs, out_buf, buf_size, out_required_size);
    return (res == WHISPER_WRAP_OK) ? is_multi : res;
}

int32_t Whisper_SetInitialPrompt(uint64_t session, const char* prompt) {
    if (session == 0) return WHISPER_WRAP_ERR_NULL_PTR;
    Session* sess = reinterpret_cast<Session*>(session);
    std::lock_guard<std::mutex> lock(sess->mtx);

    sess->initial_prompt = prompt ? prompt : "";
    return WHISPER_WRAP_OK;
}

int32_t Whisper_ConfigureVAD(
    uint64_t    session,
    int32_t     enable_vad,
    const char* vad_model_path,
    float       threshold,
    int32_t     min_speech_duration_ms,
    int32_t     min_silence_duration_ms,
    float       max_speech_duration_s,
    int32_t     speech_pad_ms,
    float       samples_overlap
) {
    if (session == 0) return WHISPER_WRAP_ERR_NULL_PTR;
    Session* sess = reinterpret_cast<Session*>(session);
    std::lock_guard<std::mutex> lock(sess->mtx);

    if (enable_vad == 0) {
        sess->vad_enabled = false;
        sess->vad_model_path.clear();
        return WHISPER_WRAP_OK;
    }

    if (!vad_model_path || std::strlen(vad_model_path) == 0) {
        sess->last_error = "VAD model path is empty";
        return WHISPER_WRAP_ERR_VAD_MODEL;
    }

    std::ifstream f(vad_model_path, std::ios::binary);
    if (!f.good()) {
        sess->last_error = "VAD model file not found: " + std::string(vad_model_path);
        return WHISPER_WRAP_ERR_VAD_MODEL;
    }

    whisper_vad_params vp = whisper_vad_default_params();
    if (threshold > 0.0f)               vp.threshold               = threshold;
    if (min_speech_duration_ms > 0)     vp.min_speech_duration_ms  = min_speech_duration_ms;
    if (min_silence_duration_ms > 0)    vp.min_silence_duration_ms = min_silence_duration_ms;
    if (max_speech_duration_s > 0.0f)   vp.max_speech_duration_s   = max_speech_duration_s;
    if (speech_pad_ms > 0)              vp.speech_pad_ms           = speech_pad_ms;
    if (samples_overlap >= 0.0f)        vp.samples_overlap         = samples_overlap;

    sess->vad_model_path = vad_model_path;
    sess->vad_params     = vp;
    sess->vad_enabled    = true;
    return WHISPER_WRAP_OK;
}

int32_t Whisper_ProcessSamples(
    uint64_t     session,
    const float* samples,
    int32_t      n_samples,
    const char*  language,
    int32_t      n_threads,
    int32_t      translate,
    int32_t      no_context,
    int32_t*     out_num_segments
) {
    if (session == 0 || !samples || n_samples <= 0) {
        return WHISPER_WRAP_ERR_NULL_PTR;
    }
    Session* sess = reinterpret_cast<Session*>(session);
    std::lock_guard<std::mutex> lock(sess->mtx);

    return RunInferenceInternal(sess, samples, n_samples, language, n_threads, translate, no_context, out_num_segments);
}

int32_t Whisper_ProcessWavFile(
    uint64_t    session,
    const char* wav_path,
    const char* language,
    int32_t     n_threads,
    int32_t     translate,
    int32_t     no_context,
    int32_t*    out_num_segments
) {
    if (session == 0 || !wav_path) {
        return WHISPER_WRAP_ERR_NULL_PTR;
    }
    Session* sess = reinterpret_cast<Session*>(session);
    std::lock_guard<std::mutex> lock(sess->mtx);

    drwav wav;
    if (!drwav_init_file(&wav, wav_path, nullptr)) {
        sess->last_error = "Failed to open WAV file";
        return WHISPER_WRAP_ERR_WAV_READ;
    }

    if (wav.channels != 1 || wav.sampleRate != kSampleRate) {
        drwav_uninit(&wav);
        sess->last_error = "WAV must be mono (1 ch) and 16000 Hz";
        return WHISPER_WRAP_ERR_WAV_READ;
    }

    std::vector<float> pcm(static_cast<size_t>(wav.totalPCMFrameCount));
    drwav_uint64 frames_read = drwav_read_pcm_frames_f32(&wav, wav.totalPCMFrameCount, pcm.data());
    drwav_uninit(&wav);

    if (frames_read == 0) {
        sess->last_error = "WAV file contains 0 audio frames";
        return WHISPER_WRAP_ERR_WAV_READ;
    }

    return RunInferenceInternal(
        sess,
        pcm.data(),
        static_cast<int32_t>(frames_read),
        language,
        n_threads,
        translate,
        no_context,
        out_num_segments
    );
}

int32_t Whisper_StreamPushAudio(
    uint64_t     session,
    const float* samples,
    int32_t      n_samples,
    int32_t      min_chunk_ms,
    int32_t      keep_overlap_ms,
    const char*  language,
    int32_t      n_threads,
    int32_t      translate,
    int32_t*     out_num_segments
) {
    if (session == 0 || !samples || n_samples <= 0 || !out_num_segments) {
        return WHISPER_WRAP_ERR_NULL_PTR;
    }
    *out_num_segments = 0;

    Session* sess = reinterpret_cast<Session*>(session);
    std::lock_guard<std::mutex> lock(sess->mtx);

    sess->stream_buffer.insert(sess->stream_buffer.end(), samples, samples + n_samples);

    const size_t min_samples = static_cast<size_t>((min_chunk_ms > 0 ? min_chunk_ms : 3000) * (kSampleRate / 1000));
    if (sess->stream_buffer.size() < min_samples) {
        return WHISPER_WRAP_OK;
    }

    int32_t res = RunInferenceInternal(
        sess,
        sess->stream_buffer.data(),
        static_cast<int32_t>(sess->stream_buffer.size()),
        language,
        n_threads,
        translate,
        1,
        out_num_segments
    );

    const size_t overlap_samples = static_cast<size_t>(std::max(0, keep_overlap_ms) * (kSampleRate / 1000));
    if (overlap_samples > 0 && sess->stream_buffer.size() > overlap_samples) {
        std::vector<float> tail(sess->stream_buffer.end() - overlap_samples, sess->stream_buffer.end());
        sess->stream_buffer.swap(tail);
    } else {
        sess->stream_buffer.clear();
    }

    return res;
}

int32_t Whisper_StreamFlush(
    uint64_t    session,
    const char* language,
    int32_t     n_threads,
    int32_t     translate,
    int32_t*    out_num_segments
) {
    if (session == 0 || !out_num_segments) {
        return WHISPER_WRAP_ERR_NULL_PTR;
    }
    *out_num_segments = 0;

    Session* sess = reinterpret_cast<Session*>(session);
    std::lock_guard<std::mutex> lock(sess->mtx);

    // Whisper требует минимум 100 мс (1600 отсчетов) на вход
    if (sess->stream_buffer.size() < static_cast<size_t>(kSampleRate / 10)) {
        sess->stream_buffer.clear();
        return WHISPER_WRAP_OK;
    }

    int32_t res = RunInferenceInternal(
        sess,
        sess->stream_buffer.data(),
        static_cast<int32_t>(sess->stream_buffer.size()),
        language,
        n_threads,
        translate,
        1,
        out_num_segments
    );

    sess->stream_buffer.clear();
    return res;
}

int32_t Whisper_StreamReset(uint64_t session) {
    if (session == 0) {
        return WHISPER_WRAP_ERR_NULL_PTR;
    }

    Session* sess = reinterpret_cast<Session*>(session);
    std::lock_guard<std::mutex> lock(sess->mtx);

    sess->stream_buffer.clear();
    return WHISPER_WRAP_OK;
}

int32_t Whisper_ResampleTo16k(
    const float* in_samples,
    int32_t      in_frames,
    int32_t      in_sample_rate,
    int32_t      in_channels,
    float*       out_samples,
    int32_t      out_capacity,
    int32_t*     out_frames
) {
    if (!in_samples || in_frames <= 0 || in_sample_rate <= 0 || in_channels <= 0 || !out_frames) {
        return WHISPER_WRAP_ERR_NULL_PTR;
    }

    const double ratio = static_cast<double>(in_sample_rate) / static_cast<double>(kSampleRate);
    const int32_t req_frames = static_cast<int32_t>(std::floor(static_cast<double>(in_frames) / ratio));
    *out_frames = req_frames;

    if (!out_samples || out_capacity < req_frames) {
        return WHISPER_WRAP_ERR_BUF_SMALL;
    }

    // 1. Сводим многоканальный звук в моно
    std::vector<float> mono(static_cast<size_t>(in_frames));
    const float inv_ch = 1.0f / static_cast<float>(in_channels);
    for (int32_t i = 0; i < in_frames; ++i) {
        float sum = 0.0f;
        const size_t base = static_cast<size_t>(i) * static_cast<size_t>(in_channels);
        for (int32_t c = 0; c < in_channels; ++c) {
            sum += in_samples[base + c];
        }
        mono[static_cast<size_t>(i)] = sum * inv_ch;
    }

    // 2. Линейная интерполяция на 16000 Гц
    if (in_sample_rate == kSampleRate) {
        std::memcpy(out_samples, mono.data(), static_cast<size_t>(req_frames) * sizeof(float));
        return WHISPER_WRAP_OK;
    }

    for (int32_t i = 0; i < req_frames; ++i) {
        const double src_pos = static_cast<double>(i) * ratio;
        const int32_t idx0 = static_cast<int32_t>(src_pos);
        const int32_t idx1 = std::min(idx0 + 1, in_frames - 1);
        const float frac = static_cast<float>(src_pos - static_cast<double>(idx0));
        out_samples[i] = mono[idx0] + (mono[idx1] - mono[idx0]) * frac;
    }

    return WHISPER_WRAP_OK;
}

int32_t Whisper_GetFullText(uint64_t session, char* out_buf, int32_t buf_size, int32_t* out_required_size) {
    if (session == 0) {
        return WHISPER_WRAP_ERR_NULL_PTR;
    }

    Session* sess = reinterpret_cast<Session*>(session);
    std::lock_guard<std::mutex> lock(sess->mtx);

    std::string full_text;
    const int n_seg = whisper_full_n_segments(sess->ctx);
    for (int i = 0; i < n_seg; ++i) {
        const char* txt = whisper_full_get_segment_text(sess->ctx, i);
        if (txt) {
            full_text += txt;
        }
    }

    return CopyStringToBuffer(full_text, out_buf, buf_size, out_required_size);
}

int32_t Whisper_GetSegment(
    uint64_t session,
    int32_t  segment_index,
    int64_t* out_start_ms,
    int64_t* out_end_ms,
    char*    out_buf,
    int32_t  buf_size,
    int32_t* out_required_size
) {
    if (session == 0) {
        return WHISPER_WRAP_ERR_NULL_PTR;
    }

    Session* sess = reinterpret_cast<Session*>(session);
    std::lock_guard<std::mutex> lock(sess->mtx);

    const int n_seg = whisper_full_n_segments(sess->ctx);
    if (segment_index < 0 || segment_index >= n_seg) {
        sess->last_error = "Segment index out of range";
        return WHISPER_WRAP_ERR_BAD_INDEX;
    }

    if (out_start_ms) {
        *out_start_ms = whisper_full_get_segment_t0(sess->ctx, segment_index) * 10;
    }
    if (out_end_ms) {
        *out_end_ms = whisper_full_get_segment_t1(sess->ctx, segment_index) * 10;
    }

    const char* txt = whisper_full_get_segment_text(sess->ctx, segment_index);
    return CopyStringToBuffer(txt ? txt : "", out_buf, buf_size, out_required_size);
}

int32_t Whisper_GetLastError(uint64_t session, char* out_buf, int32_t buf_size) {
    if (session == 0) {
        return WHISPER_WRAP_ERR_NULL_PTR;
    }

    Session* sess = reinterpret_cast<Session*>(session);
    std::lock_guard<std::mutex> lock(sess->mtx);

    return CopyStringToBuffer(sess->last_error, out_buf, buf_size, nullptr);
}

int32_t Whisper_GetSystemInfo(char* out_buf, int32_t buf_size) {
    const char* info = whisper_print_system_info();
    return CopyStringToBuffer(info ? info : "", out_buf, buf_size, nullptr);
}


