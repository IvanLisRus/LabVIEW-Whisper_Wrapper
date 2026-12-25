#ifndef WHISPER_WRAPPER_H
#define WHISPER_WRAPPER_H

#include <stdint.h>

#if defined(_WIN32) || defined(_WIN64)
    #define EXPORT_API __declspec(dllexport)
#else
    #define EXPORT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Коды возврата
#define WHISPER_WRAP_OK               0
#define WHISPER_WRAP_ERR_NULL_PTR    -1
#define WHISPER_WRAP_ERR_LOAD_MODEL  -2
#define WHISPER_WRAP_ERR_INFERENCE   -3
#define WHISPER_WRAP_ERR_WAV_READ    -4
#define WHISPER_WRAP_ERR_BAD_INDEX   -5
#define WHISPER_WRAP_ERR_BUF_SMALL   -6
#define WHISPER_WRAP_ERR_VAD_MODEL   -7

// 1. Управление сессией
EXPORT_API int32_t Whisper_CreateSession(
    const char* model_path,
    uint64_t*   out_session
);

EXPORT_API void Whisper_DestroySession(
    uint64_t session
);

// 2. Настройка Silero VAD (0 - выключен, 1 - включен)
// Если числовые параметры <= 0, применяются значения по умолчанию из whisper.cpp
EXPORT_API int32_t Whisper_ConfigureVAD(
    uint64_t    session,
    int32_t     enable_vad,
    const char* vad_model_path,
    float       threshold,
    int32_t     min_speech_duration_ms,
    int32_t     min_silence_duration_ms,
    float       max_speech_duration_s,
    int32_t     speech_pad_ms,
    float       samples_overlap
);

// 3. Распознавание для файлов и однократных записей
// translate: 0 - транскрибация на языке оригинала, 1 - перевод на английский
// no_context: 1 - отключить перенос контекста между 30с окнами (защита от зацикливания на длинных файлах)
EXPORT_API int32_t Whisper_ProcessSamples(
    uint64_t     session,
    const float* samples,
    int32_t      n_samples,
    const char*  language,
    int32_t      n_threads,
    int32_t      translate,
    int32_t      no_context,
    int32_t*     out_num_segments
);

EXPORT_API int32_t Whisper_ProcessWavFile(
    uint64_t    session,
    const char* wav_path,
    const char* language,
    int32_t     n_threads,
    int32_t     translate,
    int32_t     no_context,
    int32_t*    out_num_segments
);

// 4. Потоковый режим (Real-time захват с микрофона)
// Накапливает входящие порции звука (16 кГц, моно) во внутреннем буфере и запускает распознавание,
// когда накопилось min_chunk_ms звука. Возвращает количество новых распознанных сегментов.
EXPORT_API int32_t Whisper_StreamPushAudio(
    uint64_t     session,
    const float* samples,
    int32_t      n_samples,
    int32_t      min_chunk_ms,
    int32_t      keep_overlap_ms,
    const char*  language,
    int32_t      n_threads,
    int32_t      translate,
    int32_t*     out_num_segments
);

EXPORT_API int32_t Whisper_StreamReset(
    uint64_t session
);

// 5. Извлечение результатов (UTF-8)
EXPORT_API int32_t Whisper_GetFullText(
    uint64_t session,
    char*    out_buf,
    int32_t  buf_size,
    int32_t* out_required_size
);

EXPORT_API int32_t Whisper_GetSegment(
    uint64_t session,
    int32_t  segment_index,
    int64_t* out_start_ms,
    int64_t* out_end_ms,
    char*    out_buf,
    int32_t  buf_size,
    int32_t* out_required_size
);

// 6. Диагностика
EXPORT_API int32_t Whisper_GetLastError(
    uint64_t session,
    char*    out_buf,
    int32_t  buf_size
);

EXPORT_API int32_t Whisper_GetSystemInfo(
    char*   out_buf,
    int32_t buf_size
);

#ifdef __cplusplus
}
#endif

#endif // WHISPER_WRAPPER_H

