# LabVIEW Whisper Wrapper (`whisper.cpp`)

Кроссплатформенная C-обертка над [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) для распознавания речи (Speech-to-Text) на **CPU** в среде **LabVIEW** (через **Call Library Function Node**) под **Windows x64** и **Linux x64**.

## Возможности
* **Автономность (Zero external dependencies):** движок `whisper.cpp` и `ggml` вшиты статически внутрь `whisper_wrapper.dll` (Windows x64) и `libwhisper_wrapper.so` (Linux x64).
* **Оптимизация под CPU:** задействованы векторные инструкции `AVX`, `AVX2`, `FMA` при отключенном `-march=native` для переносимости между разными x64-процессорами.
* **Два режима работы:**
  * Пакетное распознавание WAV-файлов (16-bit PCM, 16 кГц, моно) и аудио-буферов из памяти.
  * Потоковый захват с микрофона в реальном времени (`StreamPushAudio` + `StreamFlush`) с настраиваемым скользящим окном и перекрытием.
* **Встроенный детектор речи (Silero VAD):** аппаратно-независимая фильтрация тишины перед запуском декодера Whisper.
* **Встроенный ресемплер:** сведение многоканального звука (Stereo -> Mono) и передискретизация в 16 кГц силами библиотеки.
* **Потокобезопасность:** каждая сессия защищена внутренним мьютексом (`std::mutex`).

---

## Структура репозитория

```text
whisper_wrapper/
├── .github/workflows/build.yml      # Автоматическая сборка Win64 и Linux64 в GitHub Actions
├── third_party/whisper.cpp/         # Сабмодуль ggml-org/whisper.cpp
├── ggml/                            # Локальная папка для весов моделей (.bin, в .gitignore)
│   ├── ggml-base.bin
│   └── ggml-silero-v6.2.0.bin
└── whisper_wrapper/
    ├── code/                        # Исходный код обертки (CMakeLists.txt, wrapper.h, wrapper.cpp, dr_wav.h)
    ├── labview/                     # Исходники VI / SubVI для LabVIEW
    ├── x64_linux/                   # Собранная библиотека libwhisper_wrapper.so
    └── x64_windows/                 # Собранная библиотека whisper_wrapper.dll
```

---

## Сборка

### Автоматическая сборка через GitHub Actions
При каждом `push` изменений в `whisper_wrapper/code/**` или запуске вручную во вкладке **Actions**:
1. Параллельно запускаются нативные раннеры `ubuntu-22.04` (совместимость с `glibc >= 2.35`) и `windows-latest` (MSVC, статический рантайм `/MT`).
2. Готовые библиотеки `libwhisper_wrapper.so` и `whisper_wrapper.dll` автоматически коммитятся в `whisper_wrapper/x64_linux/` и `whisper_wrapper/x64_windows/`.

### Локальная сборка (Linux / Windows)
```bash
git submodule update --init --recursive
cmake -S whisper_wrapper/code -B build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF
cmake --build build --config Release --parallel
```

---

## Настройка Call Library Function (CLF) в LabVIEW

Для всех узлов CLF установите:
* **Calling convention:** `C` (`cdecl`)
* **Thread:** `Run in any thread` (желтый узел, чтобы инференс не блокировал UI-поток LabVIEW)

### Правила сопоставления типов

| Тип в C (`wrapper.h`) | Type в LabVIEW | Data Type | Pass / Format | Примечание |
| :--- | :--- | :--- | :--- | :--- |
| `uint64_t` (вход) | `Numeric` | `Unsigned Pointer-sized Integer` | `Value` | Дескриптор сессии (`session`) |
| `uint64_t*` (выход) | `Numeric` | `Unsigned Pointer-sized Integer` | `Pointer to Value` | Возвращаемый дескриптор сессии |
| `int32_t` / `int64_t` (вход) | `Numeric` | `Signed 32-bit` / `64-bit Integer` | `Value` | Числовые параметры и размеры |
| `int32_t*` / `int64_t*` (выход) | `Numeric` | `Signed 32-bit` / `64-bit Integer` | `Pointer to Value` | Выходные счетчики и таймкоды |
| `float` (вход) | `Numeric` | `4-byte Single` (`SGL`) | `Value` | Пороги VAD |
| `const float*` / `float*` | `Array` | `4-byte Single` (`SGL`) | `Array Data Pointer` (1D) | Аудио-отсчеты 16 кГц моно |
| `const char*` (вход) | `String` | — | `C String Pointer` | Входные строки (пути, язык, промпт) |
| `char*` (выходной буфер) | `Array` | `Unsigned 8-bit Integer` (`U8`) | `Array Data Pointer` (1D) | Предварительно выделенный массив через `Initialize Array` |

> **Важно:** Для выходных строковых буферов (`char* out_buf`) всегда подавайте на вход CLF массив `U8`, выделенный через `Initialize Array` (например, на 512 или 4096 байт). Не подавайте на выходной буфер `String` с нулями, иначе LabVIEW выделит 1 байт и произойдет перезапись памяти (**Error 1097**).

---

## Справочник API (`wrapper.h`)

### 1. Управление сессией и настройками модели

* **`int32_t Whisper_CreateSession(const char* model_path, uint64_t* out_session)`**
  > Loads a GGML Whisper model from the specified file path and initializes a thread-safe CPU inference session. Returns a session handle (`out_session`) required by all subsequent calls. Returns `0` on success or a negative error code on failure.

* **`void Whisper_DestroySession(uint64_t session)`**
  > Frees the Whisper model context and releases all memory associated with the specified session handle. Call this function when transcription is complete or before closing the application.

* **`int32_t Whisper_GetSupportedLanguages(uint64_t session, char* out_buf, int32_t buf_size, int32_t* out_required_size)`**
  > Retrieves a comma-separated list of ISO language codes supported by the loaded model (e.g., `"en,zh,de,es,ru"`). Returns `1` if the model is multilingual, `0` if English-only, or a negative error code.

* **`int32_t Whisper_SetInitialPrompt(uint64_t session, const char* prompt)`**
  > Sets an optional UTF-8 initial prompt (vocabulary hints, domain-specific terms, acronyms, or punctuation style) to guide transcription accuracy. Pass an empty string `""` to clear the prompt. Returns `0` on success.

### 2. Voice Activity Detection (Silero VAD)

* **`int32_t Whisper_ConfigureVAD(uint64_t session, int32_t enable_vad, const char* vad_model_path, float threshold, int32_t min_speech_duration_ms, int32_t min_silence_duration_ms, float max_speech_duration_s, int32_t speech_pad_ms, float samples_overlap)`**
  > Enables (`1`) or disables (`0`) Silero Voice Activity Detection to filter out silence before transcription. Requires a valid path to the Silero VAD GGML model when enabled. Pass `<= 0` for numeric thresholds (and `-1.0` for `samples_overlap`) to use default values. Returns `0` on success.

  *Рекомендуемые значения для микрофона:* `threshold = 0.55`, `min_speech_duration_ms = 250`, `min_silence_duration_ms = 400`, `max_speech_duration_s = 15.0`, `speech_pad_ms = 50`, `samples_overlap = 0.1`.

### 3. Пакетное распознавание (файлы и буферы)

* **`int32_t Whisper_ProcessSamples(uint64_t session, const float* samples, int32_t n_samples, const char* language, int32_t n_threads, int32_t translate, int32_t no_context, int32_t* out_num_segments)`**
  > Runs speech recognition on a mono 16 kHz `float` (`SGL`) audio buffer normalized to `[-1.0, 1.0]`. Set `language` to an ISO code (e.g., `"ru"`, `"en"`) or `"auto"` for automatic detection. Set `translate` to `1` to translate speech into English, and `no_context` to `1` to prevent repetition loops on long recordings. Outputs the number of recognized text segments in `out_num_segments`.

* **`int32_t Whisper_ProcessWavFile(uint64_t session, const char* wav_path, const char* language, int32_t n_threads, int32_t translate, int32_t no_context, int32_t* out_num_segments)`**
  > Reads a 16-bit PCM, mono, 16 kHz WAV file directly from disk and runs speech recognition. Outputs the number of recognized segments in `out_num_segments`. Returns `0` on success or a negative error code if the file cannot be read or has an unsupported format.

### 4. Потоковое распознавание (микрофон в реальном времени)

* **`int32_t Whisper_StreamPushAudio(uint64_t session, const float* samples, int32_t n_samples, int32_t min_chunk_ms, int32_t keep_overlap_ms, const char* language, int32_t n_threads, int32_t translate, int32_t* out_num_segments)`**
  > Appends incoming mono 16 kHz audio samples to the internal streaming buffer. Once at least `min_chunk_ms` of audio has accumulated, runs inference and retains `keep_overlap_ms` of trailing audio to preserve words across chunk boundaries. Outputs the number of newly transcribed segments in `out_num_segments`.

* **`int32_t Whisper_StreamFlush(uint64_t session, const char* language, int32_t n_threads, int32_t translate, int32_t* out_num_segments)`**
  > Forces transcription of any remaining audio in the internal streaming buffer (if at least 100 ms is present) and clears the buffer. Call this function when stopping live microphone capture. Outputs the number of segments in `out_num_segments`.

* **`int32_t Whisper_StreamReset(uint64_t session)`**
  > Clears the internal streaming audio buffer without running inference. Use this to discard buffered audio on pause or reset. Returns `0` on success.

### 5. Предварительная обработка аудио

* **`int32_t Whisper_ResampleTo16k(const float* in_samples, int32_t in_frames, int32_t in_sample_rate, int32_t in_channels, float* out_samples, int32_t out_capacity, int32_t* out_frames)`**
  > Downmixes multi-channel interleaved `float` (`SGL`) audio to mono and resamples it from `in_sample_rate` to 16 kHz. Writes the resulting samples into the pre-allocated `out_samples` buffer (up to `out_capacity`) and outputs the actual frame count in `out_frames`.

  *Расчет размера буфера:* `out_capacity = ceil(in_frames * 16000 / in_sample_rate) + 16`.

### 6. Извлечение результатов и диагностика

* **`int32_t Whisper_GetFullText(uint64_t session, char* out_buf, int32_t buf_size, int32_t* out_required_size)`**
  > Concatenates all recognized segments from the last inference call into a single null-terminated UTF-8 string in `out_buf`. Outputs the required buffer size (including `\0`) in `out_required_size`. Returns `-6` if `buf_size` is too small.

* **`int32_t Whisper_GetSegment(uint64_t session, int32_t segment_index, int64_t* out_start_ms, int64_t* out_end_ms, char* out_buf, int32_t buf_size, int32_t* out_required_size)`**
  > Retrieves the start time (`out_start_ms`), end time (`out_end_ms`), and UTF-8 text of a specific segment by zero-based `segment_index` (`0` to `out_num_segments - 1`). Outputs the required buffer size in `out_required_size`.

* **`int32_t Whisper_GetLastError(uint64_t session, char* out_buf, int32_t buf_size)`**
  > Copies the human-readable error message from the last failed operation in the specified session into `out_buf`.

* **`int32_t Whisper_GetSystemInfo(char* out_buf, int32_t buf_size)`**
  > Copies a diagnostic string listing enabled CPU instruction sets (such as `AVX`, `AVX2`, `FMA`) into `out_buf`.

---

## Коды возврата

| Код | Константа | Описание |
| :--- | :--- | :--- |
| `0` | `WHISPER_WRAP_OK` | Успешное выполнение |
| `-1` | `WHISPER_WRAP_ERR_NULL_PTR` | Передан нулевой указатель (`session == 0` или пустой массив) |
| `-2` | `WHISPER_WRAP_ERR_LOAD_MODEL` | Не удалось загрузить `.bin` модель Whisper |
| `-3` | `WHISPER_WRAP_ERR_INFERENCE` | Ошибка инференса (например, неверный код языка) |
| `-4` | `WHISPER_WRAP_ERR_WAV_READ` | Ошибка чтения WAV или неверный формат (требуется 16 кГц, моно, 16-бит PCM) |
| `-5` | `WHISPER_WRAP_ERR_BAD_INDEX` | Индекс сегмента вне диапазона `0 .. out_num_segments - 1` |
| `-6` | `WHISPER_WRAP_ERR_BUF_SMALL` | Недостаточный размер выходного буфера (нужный размер записан в `out_required_size` / `out_frames`) |
| `-7` | `WHISPER_WRAP_ERR_VAD_MODEL` | Файл модели Silero VAD не найден или не указан при `enable_vad = 1` |

