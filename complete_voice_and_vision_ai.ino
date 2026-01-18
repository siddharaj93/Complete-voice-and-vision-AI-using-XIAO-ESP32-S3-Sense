// Modified code with SD card completely removed - uses in-memory audio buffering
#include "esp_camera.h"
#define CAMERA_MODEL_XIAO_ESP32S3
#include "camera_pins.h"

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <base64.h>
#include "driver/i2s_pdm.h"
#include "driver/gpio.h"
#include "Audio.h"

// ===== PIN MAPPING =====
#define I2S_MIC_PORT I2S_NUM_0
#define PDM_CLK_GPIO (gpio_num_t)42
#define PDM_DIN_GPIO (gpio_num_t)41

#define I2S_DOUT (gpio_num_t)2
#define I2S_BCLK (gpio_num_t)6
#define I2S_LRC (gpio_num_t)5 

constexpr int kImageButtonPin = D3; // Image/voice button
constexpr int kVoiceButtonPin = D2; // Voice-only button

constexpr char kSsid[] = "Your_WIFI_SSID";
constexpr char kPassword[] = "Your_WIFI_Password";
constexpr char kGeminiApiKey[] = "Your_Gemini_API_Key";
constexpr char kGeminiModel[] = "gemini-2.5-flash-lite";
constexpr char kGeminiBaseUrl[] = "https://generativelanguage.googleapis.com/v1beta/models/";
constexpr char kElevenLabsApiKey[] = "Your_ElevenLabs_API_key";
constexpr char kElevenLabsSttUrl[] = "https://api.elevenlabs.io/v1/speech-to-text";

constexpr uint8_t kMaxWiFiRetries = 30;
constexpr uint8_t kFrameAttempts = 3;
constexpr uint32_t kReArmDelayMs = 100;
constexpr unsigned long kDebounceMs = 40;

// Audio settings
#define SAMPLE_RATE 16000U
#define SAMPLE_BITS 16
#define WAV_HEADER_SIZE 44
#define VOLUME_GAIN 2
#define MAX_RECORD_TIME_SEC 8

// In-memory audio buffer (8 seconds max)
constexpr size_t MAX_AUDIO_BUFFER_SIZE = SAMPLE_RATE * 2 * MAX_RECORD_TIME_SEC; // 16kHz * 2 bytes * 8 sec = 256KB
uint8_t* audio_buffer = nullptr;
size_t audio_buffer_used = 0;

constexpr framesize_t kFramePlan[] = {
    FRAMESIZE_VGA
};

constexpr uint32_t kXclkPlan[] = {20000000UL, 16000000UL};

// Cleaned prompt string
const char *default_analysis_prompt = R"PROMPT(Analyze this image and answer in very very short and only answer in English)PROMPT";

bool psram_present = false;
bool camera_ready = false;
framesize_t active_frame_size = FRAMESIZE_VGA;
uint32_t active_xclk = 0;

// Button state variables
bool last_image_button_state = HIGH;
bool last_voice_button_state = HIGH;
unsigned long last_edge_ms = 0;

i2s_chan_handle_t rx_handle = NULL;
bool i2s_initialized = false;

Audio audio(1);

// Pre-allocated buffers for performance
uint8_t* i2s_buffer = nullptr;
const size_t I2S_BUFFER_SIZE = 2048;

// WiFi client reuse
WiFiClientSecure *persistent_client = nullptr;
HTTPClient *persistent_http = nullptr;

// Pre-allocated JSON documents
DynamicJsonDocument* gemini_doc = nullptr;
DynamicJsonDocument* response_doc = nullptr;

// Forward declarations
bool init_i2s_pdm();
void deinit_i2s_pdm();
String sendTextToGemini(const String &user_question);
void performVoiceOnlyAnalyze();

// ===== TTS HELPER FUNCTIONS =====

inline bool isEndOfSentence(char c) {
    return c == ' ' || c == '.' || c == '?' || c == '!' || c == ',';
}

void speakAnswer(const String& answer) {
    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("WiFi disconnected, cannot perform TTS.");
        return;
    }
    
    String trimmed = answer;
    trimmed.trim();
    
    if (trimmed.isEmpty()) {
        Serial.println("Empty answer, nothing to speak");
        return;
    }
    
    // Chunking for long answers
    const int chunkSize = 90;
    int len = trimmed.length();
    int start = 0;
    
    Serial.println("Starting TTS playback with chunking...");
    Serial.printf("Total length: %d characters\n", len);
    
    while (start < len) {
        int end = min(start + chunkSize, len);
        int chunkEnd = end;
        
        // Find natural break point
        while (chunkEnd > start && !isEndOfSentence(trimmed.charAt(chunkEnd))) {
            chunkEnd--;
        }
        if (chunkEnd == start) chunkEnd = end;
        
        String chunk = trimmed.substring(start, chunkEnd);
        Serial.printf("Speaking chunk: '%s'\n", chunk.c_str());
        
        audio.connecttospeech(chunk.c_str(), "en");
        
        while(audio.isRunning()) {
            audio.loop();
            delay(1);
        }
        
        start = chunkEnd;
        while (start < len && isEndOfSentence(trimmed.charAt(start))) {
            start++;
        }
    }
    
    while(audio.isRunning()) {
        audio.loop();
    }
    
    Serial.println("TTS playback finished.");
}

// ===== I2S PDM FUNCTIONS =====

bool init_i2s_pdm() {
    if (i2s_initialized) return true;
    
    Serial.println("Initializing I2S PDM...");

    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_MIC_PORT, I2S_ROLE_MASTER);
    chan_cfg.auto_clear = true;

    if (i2s_new_channel(&chan_cfg, NULL, &rx_handle) != ESP_OK) {
        Serial.println("Failed to create I2S channel");
        return false;
    }

    i2s_pdm_rx_config_t pdm_rx_cfg = {
        .clk_cfg = I2S_PDM_RX_CLK_DEFAULT_CONFIG(SAMPLE_RATE),
        .slot_cfg = I2S_PDM_RX_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .clk = PDM_CLK_GPIO,
            .din = PDM_DIN_GPIO,
            .invert_flags = { .clk_inv = false },
        },
    };

    if (i2s_channel_init_pdm_rx_mode(rx_handle, &pdm_rx_cfg) != ESP_OK) return false;
    if (i2s_channel_enable(rx_handle) != ESP_OK) return false;

    i2s_initialized = true;
    return true;
}

void deinit_i2s_pdm() {
    if (rx_handle != NULL) {
        i2s_channel_disable(rx_handle);
        i2s_del_channel(rx_handle);
        rx_handle = NULL;
        i2s_initialized = false;
    }
}

void generate_wav_header(uint8_t* wav_header, uint32_t wav_size, uint32_t sample_rate) {
    uint32_t file_size = wav_size + WAV_HEADER_SIZE - 8;
    uint32_t byte_rate = sample_rate * SAMPLE_BITS / 8;

    const uint8_t header[] = {
        'R', 'I', 'F', 'F',
        (uint8_t)file_size, (uint8_t)(file_size >> 8), (uint8_t)(file_size >> 16), (uint8_t)(file_size >> 24),
        'W', 'A', 'V', 'E',
        'f', 'm', 't', ' ',
        0x10, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x01, 0x00,
        (uint8_t)sample_rate, (uint8_t)(sample_rate >> 8), (uint8_t)(sample_rate >> 16), (uint8_t)(sample_rate >> 24),
        (uint8_t)byte_rate, (uint8_t)(byte_rate >> 8), (uint8_t)(byte_rate >> 16), (uint8_t)(byte_rate >> 24),
        0x02, 0x00, 0x10, 0x00,
        'd', 'a', 't', 'a',
        (uint8_t)wav_size, (uint8_t)(wav_size >> 8), (uint8_t)(wav_size >> 16), (uint8_t)(wav_size >> 24),
    };
    memcpy(wav_header, header, sizeof(header));
}

bool record_wav_to_memory() {
    if (!i2s_initialized && !init_i2s_pdm()) {
        Serial.println("I2S not initialized!");
        return false;
    }

    if (!audio_buffer) {
        Serial.println("Audio buffer not allocated!");
        return false;
    }

    if (!i2s_buffer) {
        i2s_buffer = (uint8_t*)malloc(I2S_BUFFER_SIZE);
    }
    
    if (!i2s_buffer) {
        Serial.println("Failed to allocate I2S buffer!");
        return false;
    }

    // Reserve space for WAV header
    audio_buffer_used = WAV_HEADER_SIZE;
    size_t audio_data_size = 0;
    
    unsigned long startTime = millis();

    Serial.println("Recording... (hold button)");

    // Record while button is pressed
    while ((digitalRead(kImageButtonPin) == LOW || digitalRead(kVoiceButtonPin) == LOW) && 
           (millis() - startTime < MAX_RECORD_TIME_SEC * 1000)) {
        
        size_t bytes_read = 0;
        if (i2s_channel_read(rx_handle, i2s_buffer, I2S_BUFFER_SIZE, &bytes_read, pdMS_TO_TICKS(100)) != ESP_OK) 
            continue;

        // Check if we have space
        if (audio_buffer_used + bytes_read > MAX_AUDIO_BUFFER_SIZE) {
            Serial.println("Audio buffer full!");
            break;
        }

        // Apply volume gain
        int16_t* samples = (int16_t*)i2s_buffer;
        size_t sample_count = bytes_read / 2;
        
        for (size_t i = 0; i < sample_count; i++) {
            int32_t amp = samples[i] << VOLUME_GAIN;
            samples[i] = (int16_t)constrain(amp, -32768, 32767);
        }

        // Copy to audio buffer
        memcpy(audio_buffer + audio_buffer_used, i2s_buffer, bytes_read);
        audio_buffer_used += bytes_read;
        audio_data_size += bytes_read;
    }

    // Generate and write WAV header at the beginning
    generate_wav_header(audio_buffer, audio_data_size, SAMPLE_RATE);

    Serial.printf("Recording finished: %d bytes (including header)\n", audio_buffer_used);
    return audio_data_size > 0;
}

String send_memory_to_elevenlabs_stt() {
    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("WiFi not connected");
        return "";
    }

    if (!audio_buffer || audio_buffer_used == 0) {
        Serial.println("No audio data in buffer");
        return "";
    }

    if (audio_buffer_used > 500000) {
        Serial.println("Audio buffer too large");
        return "";
    }

    if (!persistent_http) {
        persistent_http = new HTTPClient();
    }
    
    persistent_http->begin(kElevenLabsSttUrl);
    persistent_http->setTimeout(20000);
    persistent_http->setConnectTimeout(6000);
    persistent_http->addHeader("xi-api-key", kElevenLabsApiKey);

    String boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW";
    persistent_http->addHeader("Content-Type", "multipart/form-data; boundary=" + boundary);

    String body_start = "--" + boundary + "\r\nContent-Disposition: form-data; name=\"model_id\"\r\n\r\nscribe_v1\r\n--" + boundary + "\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n";
    String body_end = "\r\n--" + boundary + "--\r\n";
    
    size_t total_size = body_start.length() + audio_buffer_used + body_end.length();
    uint8_t* complete_body = (uint8_t*)malloc(total_size);

    if (!complete_body) {
        Serial.println("Failed to allocate memory for HTTP body");
        persistent_http->end();
        return "";
    }

    memcpy(complete_body, body_start.c_str(), body_start.length());
    memcpy(complete_body + body_start.length(), audio_buffer, audio_buffer_used);
    memcpy(complete_body + body_start.length() + audio_buffer_used, body_end.c_str(), body_end.length());

    Serial.println("Sending to ElevenLabs STT...");

    int httpResponseCode = persistent_http->POST(complete_body, total_size);
    free(complete_body);

    String transcription = "";
    
    if (httpResponseCode == 200) {
        String response = persistent_http->getString();
        DynamicJsonDocument doc(2048);
        if (deserializeJson(doc, response) == DeserializationError::Ok) {
            if (doc.containsKey("text")) {
                transcription = doc["text"].as<String>();
            }
        }
    } else {
        Serial.printf("HTTP Error: %d\n", httpResponseCode);
        Serial.println(persistent_http->getString());
    }

    persistent_http->end();
    
    // Clear buffer after use
    audio_buffer_used = 0;
    
    return transcription;
}

// ===== CAMERA FUNCTIONS =====

bool initCameraProfile(framesize_t frame_size, uint32_t xclk_hz) {
    camera_config_t config = {};
    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;
    config.pin_d0 = Y2_GPIO_NUM;
    config.pin_d1 = Y3_GPIO_NUM;
    config.pin_d2 = Y4_GPIO_NUM;
    config.pin_d3 = Y5_GPIO_NUM;
    config.pin_d4 = Y6_GPIO_NUM;
    config.pin_d5 = Y7_GPIO_NUM;
    config.pin_d6 = Y8_GPIO_NUM;
    config.pin_d7 = Y9_GPIO_NUM;
    config.pin_xclk = XCLK_GPIO_NUM;
    config.pin_pclk = PCLK_GPIO_NUM;
    config.pin_vsync = VSYNC_GPIO_NUM;
    config.pin_href = HREF_GPIO_NUM;
    config.pin_sccb_sda = SIOD_GPIO_NUM;
    config.pin_sccb_scl = SIOC_GPIO_NUM;
    config.pin_pwdn = PWDN_GPIO_NUM;
    config.pin_reset = RESET_GPIO_NUM;

    config.xclk_freq_hz = xclk_hz;
    config.frame_size = frame_size;
    config.pixel_format = PIXFORMAT_JPEG;
    config.grab_mode = psram_present ? CAMERA_GRAB_LATEST : CAMERA_GRAB_WHEN_EMPTY;
    config.fb_location = psram_present ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
    config.jpeg_quality = psram_present ? 12 : 15;
    config.fb_count = psram_present ? 2 : 1;

    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) {
        return false;
    }

    sensor_t *s = esp_camera_sensor_get();
    if (!s) {
        esp_camera_deinit();
        return false;
    }

    if (s->id.PID == OV3660_PID) {
        s->set_vflip(s, 1);
        s->set_brightness(s, 1);
        s->set_saturation(s, -2);
    }

    s->set_framesize(s, frame_size);
    active_frame_size = frame_size;
    active_xclk = xclk_hz;
    return true;
}

bool initCamera() {
    for (framesize_t frame_size : kFramePlan) {
        for (uint32_t xclk : kXclkPlan) {
            if (initCameraProfile(frame_size, xclk)) {
                camera_ready = true;
                return true;
            }
            delay(50);
        }
    }
    camera_ready = false;
    return false;
}

String captureAndEncodeImage() {
    if (!camera_ready && !initCamera()) {
        return "";
    }

    for (uint8_t attempt = 1; attempt <= kFrameAttempts; ++attempt) {
        camera_fb_t *fb = esp_camera_fb_get();
        if (fb && fb->len > 0) {
            Serial.printf("Frame captured (%d bytes)\n", fb->len);
            String encoded = base64::encode(fb->buf, fb->len);
            esp_camera_fb_return(fb);
            return encoded;
        }

        if (fb) esp_camera_fb_return(fb);
        delay(100);
    }

    esp_camera_deinit();
    camera_ready = false;
    return "";
}

// ===== WIFI HELPERS =====

bool connectToWiFi() {
    Serial.printf("Connecting to WiFi: %s\n", kSsid);
    WiFi.mode(WIFI_STA);
    WiFi.disconnect(true);
    delay(50);
    WiFi.begin(kSsid, kPassword);

    for (uint8_t attempt = 0; attempt < kMaxWiFiRetries; ++attempt) {
        if (WiFi.status() == WL_CONNECTED) {
            Serial.print("\nWiFi connected. IP: ");
            Serial.println(WiFi.localIP());
            return true;
        }
        Serial.print(".");
        delay(500);
    }

    Serial.println("\nWiFi connection failed.");
    return false;
}

inline bool ensureWiFi() {
    if (WiFi.status() == WL_CONNECTED) {
        return true;
    }
    Serial.println("WiFi dropped. Reconnecting...");
    return connectToWiFi();
}

String buildGeminiUrl() {
    String url = String(kGeminiBaseUrl) + kGeminiModel + ":generateContent?key=" + kGeminiApiKey;
    return url;
}

// ===== GEMINI API FUNCTIONS =====

String sendTextToGemini(const String &user_question) {
    if (user_question.isEmpty() || !ensureWiFi()) {
        Serial.println("Skipping Gemini request: WiFi or question missing.");
        return "";
    }

    if (!persistent_client) {
        persistent_client = new WiFiClientSecure();
        persistent_client->setInsecure();
    }

    if (!persistent_http) {
        persistent_http = new HTTPClient();
    }

    String full_url = buildGeminiUrl();

    if (!persistent_http->begin(*persistent_client, full_url)) {
        Serial.println("HTTP begin failed.");
        return "";
    }

    persistent_http->setTimeout(35000);
    persistent_http->setConnectTimeout(8000);
    persistent_http->addHeader("Content-Type", "application/json");

    size_t json_size = user_question.length() + 1024;
    if (json_size < 4096) json_size = 4096;

    if (!gemini_doc) {
        gemini_doc = new DynamicJsonDocument(json_size);
    } else if (gemini_doc->capacity() < json_size) {
        delete gemini_doc;
        gemini_doc = new DynamicJsonDocument(json_size);
    } else {
        gemini_doc->clear();
    }

    JsonArray contents = gemini_doc->createNestedArray("contents");
    JsonObject content = contents.createNestedObject();
    JsonArray parts = content.createNestedArray("parts");
    parts.createNestedObject()["text"] = user_question;

    String payload;
    serializeJson(*gemini_doc, payload);

    Serial.println("Sending text-only to Gemini...");

    int code = persistent_http->POST(payload);
    if (code <= 0) {
        Serial.printf("HTTP POST failed with code: %d\n", code);
        persistent_http->end();
        return "";
    }

    String analysis;
    String body = persistent_http->getString();

    if (code == 200) {
        if (!response_doc) {
            response_doc = new DynamicJsonDocument(32768);
        } else {
            response_doc->clear();
        }
        
        if (deserializeJson(*response_doc, body) == DeserializationError::Ok) {
            if (response_doc->containsKey("candidates")) {
                JsonArray candidates = (*response_doc)["candidates"];
                if (candidates.size() > 0) {
                    JsonObject candidate = candidates[0];
                    JsonObject content_out = candidate["content"];
                    JsonArray resp_parts = content_out["parts"];
                    if (resp_parts.size() > 0 && resp_parts[0].containsKey("text")) {
                        analysis = resp_parts[0]["text"].as<String>();
                    }
                }
            }
        } else {
            Serial.println("JSON Deserialization failed.");
        }
    } else {
        Serial.printf("Gemini HTTP Error: %d\n", code);
        Serial.println(body);
    }

    persistent_http->end();
    return analysis;
}

String sendImageToGemini(const String &base64Image, const String &user_question) {
    if (base64Image.isEmpty() || !ensureWiFi()) {
        return "";
    }

    if (!persistent_client) {
        persistent_client = new WiFiClientSecure();
        persistent_client->setInsecure();
    }

    if (!persistent_http) {
        persistent_http = new HTTPClient();
    }

    String full_url = buildGeminiUrl();

    if (!persistent_http->begin(*persistent_client, full_url)) {
        return "";
    }

    persistent_http->setTimeout(35000);
    persistent_http->setConnectTimeout(8000);
    persistent_http->addHeader("Content-Type", "application/json");

    String final_prompt;
    if (user_question.length() > 0) {
        final_prompt = "User question: " + user_question + "\n\nBased on the image, answer the user's question in very-very short and always answer in English.:";
    } else {
        final_prompt = default_analysis_prompt;
    }

    size_t json_size = base64Image.length() + final_prompt.length() + 2048;
    if (json_size < 16384) json_size = 16384;

    if (!gemini_doc) {
        gemini_doc = new DynamicJsonDocument(json_size);
    } else if (gemini_doc->capacity() < json_size) {
        delete gemini_doc;
        gemini_doc = new DynamicJsonDocument(json_size);
    } else {
        gemini_doc->clear();
    }

    JsonArray contents = gemini_doc->createNestedArray("contents");
    JsonObject content = contents.createNestedObject();
    JsonArray parts = content.createNestedArray("parts");

    JsonObject text_part = parts.createNestedObject();
    text_part["text"] = final_prompt;

    JsonObject image_part = parts.createNestedObject();
    JsonObject inline_data = image_part.createNestedObject("inline_data");
    inline_data["mime_type"] = "image/jpeg";
    inline_data["data"] = base64Image;

    String payload;
    serializeJson(*gemini_doc, payload);

    int code = persistent_http->POST(payload);
    if (code <= 0) {
        persistent_http->end();
        return "";
    }

    String analysis;
    String body = persistent_http->getString();
    
    if (code == 200) {
        if (!response_doc) {
            response_doc = new DynamicJsonDocument(32768);
        } else {
            response_doc->clear();
        }
        
        if (deserializeJson(*response_doc, body) == DeserializationError::Ok) {
            if (response_doc->containsKey("candidates")) {
                JsonArray candidates = (*response_doc)["candidates"];
                if (candidates.size() > 0) {
                    JsonObject candidate = candidates[0];
                    JsonObject content_out = candidate["content"];
                    JsonArray resp_parts = content_out["parts"];
                    if (resp_parts.size() > 0 && resp_parts[0].containsKey("text")) {
                        analysis = resp_parts[0]["text"].as<String>();
                    }
                }
            }
        }
    }

    persistent_http->end();
    return analysis;
}

// ===== CORE LOGIC FUNCTIONS =====

void performCaptureAndAnalyze() {
    Serial.println("\n>>> Image + Voice Button (D3) pressed <<<");
    
    // Step 1: Capture image
    Serial.println("[1/3] Capturing image...");
    if (!camera_ready && !initCamera()) {
        speakAnswer("Sorry, the camera is not available.");
        return;
    }

    String base64Image = captureAndEncodeImage();
    if (base64Image.isEmpty()) {
        speakAnswer("Sorry, I couldn't capture the image.");
        return;
    }
    Serial.println("✓ Image captured!");
    
    // Step 2: Record audio
    Serial.println("[2/3] Recording audio...🗣️");
    delay(100);

    bool recorded = record_wav_to_memory();
    
    String user_question = "";
    if (recorded) {
        user_question = send_memory_to_elevenlabs_stt();
        
        if (user_question.length() > 0) {
            Serial.println("Question: " + user_question);
        }
    }

    // Step 3: Send to Gemini
    Serial.println("[3/3] Analyzing image and question...");
    String analysis = sendImageToGemini(base64Image, user_question);

    if (analysis.length()) {
        Serial.println("\n=== ANALYSIS ===");
        Serial.println(analysis);
        Serial.println("================\n");
        
        speakAnswer(analysis);
    } else {
        speakAnswer("Sorry, I couldn't analyze the image or get a response.");
    }
}

void performVoiceOnlyAnalyze() {
    Serial.println("\n>>> Voice Only Button (D2) pressed <<<");

    // Step 1: Record audio
    Serial.println("[1/2] Recording audio...🗣️");
    delay(100);

    bool recorded = record_wav_to_memory();
    
    String user_question = "";
    if (recorded) {
        user_question = send_memory_to_elevenlabs_stt();
        
        if (user_question.length() > 0) {
            Serial.println("Question: " + user_question);
        }
    }

    if (user_question.isEmpty()) {
        speakAnswer("I couldn't hear a question. Please try again.");
        return;
    }

    // Step 2: Send to Gemini
    Serial.println("[2/2] Sending question to Gemini...");
    String analysis = sendTextToGemini("Answer the user's question in very short:" + user_question);

    if (analysis.length()) {
        Serial.println("\n=== RESPONSE ===");
        Serial.println(analysis);
        Serial.println("================\n");
        
        speakAnswer(analysis);
    } else {
        speakAnswer("Sorry, I couldn't get a response from the AI assistant.");
    }
}

// ===== SETUP AND LOOP =====

void setup() {
    Serial.begin(460800);
    Serial.println("\n=== XIAO ESP32S3 Voice AI (No SD Card) ===");

    pinMode(kImageButtonPin, INPUT_PULLUP);
    pinMode(kVoiceButtonPin, INPUT_PULLUP);
    
    last_image_button_state = digitalRead(kImageButtonPin);
    last_voice_button_state = digitalRead(kVoiceButtonPin);

    psram_present = psramFound();
    Serial.printf("PSRAM: %s\n", psram_present ? "enabled" : "not detected");

    // Allocate audio buffer in PSRAM if available, otherwise regular RAM
    if (psram_present) {
        audio_buffer = (uint8_t*)ps_malloc(MAX_AUDIO_BUFFER_SIZE);
        Serial.println("Audio buffer allocated in PSRAM");
    } else {
        audio_buffer = (uint8_t*)malloc(MAX_AUDIO_BUFFER_SIZE);
        Serial.println("Audio buffer allocated in RAM");
    }

    if (!audio_buffer) {
        Serial.println("CRITICAL: Failed to allocate audio buffer!");
        while(1) delay(1000);
    }

    init_i2s_pdm();
    Serial.println("Microphone initialized on I2S Port 0");

    // Initialize speaker on I2S Port 1 (Audio library)
    audio.setPinout(I2S_BCLK, I2S_LRC, I2S_DOUT);
    audio.setVolume(80);  // 0-21 range
    Serial.println("Speaker initialized on I2S Port 1");

    initCamera();

    connectToWiFi();

    // Pre-allocate persistent objects
    persistent_client = new WiFiClientSecure();
    persistent_client->setInsecure();
    
    persistent_http = new HTTPClient();
    
    Serial.println("\n=== READY ===");
    Serial.println("Press D3 for Image & Voice Assistant (captures image).");
    Serial.println("Press D2 for Voice-Only Assistant (no image capture).");
    Serial.printf("Audio buffer size: %d bytes (%d seconds max)\n", MAX_AUDIO_BUFFER_SIZE, MAX_RECORD_TIME_SEC);
}

void loop() {
    audio.loop();
    
    unsigned long now = millis();

    // --- D3 (Image + Voice) Button Logic ---
    bool current_image_state = digitalRead(kImageButtonPin);
    if (current_image_state != last_image_button_state && (now - last_edge_ms) > kDebounceMs) {
        last_edge_ms = now;
        if (current_image_state == LOW) {
            performCaptureAndAnalyze();
            // Wait for button release
            while (digitalRead(kImageButtonPin) == LOW) {
                audio.loop();
                delay(10);
            }
            delay(kReArmDelayMs);
        }
    }
    last_image_button_state = current_image_state;

    // --- D2 (Voice Only) Button Logic ---
    bool current_voice_state = digitalRead(kVoiceButtonPin);
    if (current_voice_state != last_voice_button_state && (now - last_edge_ms) > kDebounceMs) {
        last_edge_ms = now;
        if (current_voice_state == LOW) {
            performVoiceOnlyAnalyze();
            // Wait for button release
            while (digitalRead(kVoiceButtonPin) == LOW) {
                audio.loop();
                delay(10);
            }
            delay(kReArmDelayMs);
        }
    }
    last_voice_button_state = current_voice_state;
}