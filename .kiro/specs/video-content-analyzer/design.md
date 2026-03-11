# Design Document: Video Content Analyzer

## Overview

Video Content Analyzer - это Python-приложение для комплексного анализа видеофайлов. Система извлекает и анализирует визуальный контент, аудиодорожку, метаданные и создает подробное текстовое описание содержимого видео. Основные возможности включают многоязычное распознавание речи (русский, украинский, белорусский, польский, китайский, японский и другие), анализ визуальных сцен с использованием моделей компьютерного зрения, и генерацию структурированных отчетов.

## Architecture

Система построена по модульной архитектуре с четким разделением ответственности:

```
┌─────────────────────────────────────────────────────────────┐
│                     Main Application                         │
│                   (VideoAnalyzer)                            │
└────────────┬────────────────────────────────────────────────┘
             │
             ├──────────────┬──────────────┬──────────────┬────────────────┐
             │              │              │              │                │
             ▼              ▼              ▼              ▼                ▼
    ┌────────────┐  ┌─────────────┐ ┌──────────────┐ ┌──────────┐ ┌──────────────┐
    │   Video    │  │   Visual    │ │    Audio     │ │ Metadata │ │   Content    │
    │  Loader    │  │  Analyzer   │ │   Analyzer   │ │Extractor │ │ Summarizer   │
    └────────────┘  └─────────────┘ └──────────────┘ └──────────┘ └──────────────┘
         │               │                 │               │              │
         │               │                 │               │              │
         ▼               ▼                 ▼               ▼              ▼
    ┌────────────┐  ┌─────────────┐ ┌──────────────┐ ┌──────────┐ ┌──────────────┐
    │  OpenCV/   │  │ CLIP/BLIP   │ │   Whisper    │ │ FFmpeg   │ │     LLM      │
    │  FFmpeg    │  │   Models    │ │    Model     │ │  Probe   │ │   (GPT-4)    │
    └────────────┘  └─────────────┘ └──────────────┘ └──────────┘ └──────────────┘
```

### Technology Stack

**Video Processing:**
- `opencv-python` - извлечение кадров и базовая обработка видео
- `ffmpeg-python` - работа с видео/аудио форматами, извлечение метаданных
- `moviepy` - дополнительная обработка видео

**Visual Analysis:**
- `transformers` (Hugging Face) - доступ к vision-language моделям
- `CLIP` (OpenAI) - понимание визуального контента через текстовые описания
- `BLIP-2` - генерация описаний изображений
- `torch` - backend для моделей машинного обучения

**Audio & Speech Recognition:**
- `openai-whisper` - многоязычное распознавание речи (99+ языков)
- `pydub` - обработка аудио
- `librosa` - анализ аудио характеристик

**Content Summarization:**
- `openai` API - GPT-4 для генерации связных описаний
- `langchain` - оркестрация LLM запросов

**Utilities:**
- `tqdm` - отображение прогресса
- `python-dotenv` - управление конфигурацией

## Components and Interfaces

### 1. VideoLoader

**Responsibility:** Загрузка и валидация видеофайлов

**Interface:**
```python
class VideoLoader:
    def __init__(self, video_path: str):
        """Initialize with video file path"""
        
    def validate(self) -> bool:
        """Validate video file exists and is supported"""
        
    def get_video_info(self) -> Dict[str, Any]:
        """Extract basic video information (duration, fps, resolution, codec)"""
        
    def load(self) -> cv2.VideoCapture:
        """Load video for processing"""
```

**Key Methods:**
- `validate()` - проверяет существование файла и поддерживаемый формат
- `get_video_info()` - возвращает метаданные: длительность, FPS, разрешение, кодек
- `load()` - создает объект VideoCapture для чтения кадров

### 2. VisualAnalyzer

**Responsibility:** Анализ визуального содержимого видео

**Interface:**
```python
class VisualAnalyzer:
    def __init__(self, model_name: str = "Salesforce/blip2-opt-2.7b"):
        """Initialize with vision-language model"""
        
    def extract_keyframes(self, video: cv2.VideoCapture, 
                         interval_seconds: float = 2.0) -> List[np.ndarray]:
        """Extract keyframes at specified intervals"""
        
    def analyze_frame(self, frame: np.ndarray) -> str:
        """Generate description for a single frame"""
        
    def detect_scene_changes(self, frames: List[np.ndarray]) -> List[int]:
        """Detect scene transitions"""
        
    def analyze_video(self, video: cv2.VideoCapture, 
                     sampling_rate: float = 2.0) -> List[Dict[str, Any]]:
        """Analyze entire video and return timestamped descriptions"""
```

**Key Methods:**
- `extract_keyframes()` - извлекает ключевые кадры с заданным интервалом
- `analyze_frame()` - генерирует текстовое описание кадра используя BLIP-2
- `detect_scene_changes()` - определяет смену сцен по изменению контента
- `analyze_video()` - полный анализ видео с временными метками

**Models Used:**
- BLIP-2 для генерации описаний изображений
- CLIP для классификации сцен (опционально)

### 3. AudioAnalyzer

**Responsibility:** Анализ аудиодорожки и распознавание речи

**Interface:**
```python
class AudioAnalyzer:
    def __init__(self, model_size: str = "base", device: str = "cpu"):
        """Initialize Whisper model"""
        
    def extract_audio(self, video_path: str, output_path: str = "temp_audio.wav") -> str:
        """Extract audio track from video"""
        
    def transcribe(self, audio_path: str, 
                  language: Optional[str] = None) -> Dict[str, Any]:
        """Transcribe audio to text with timestamps"""
        
    def detect_language(self, audio_path: str) -> str:
        """Auto-detect spoken language"""
        
    def analyze_audio(self, video_path: str) -> Dict[str, Any]:
        """Complete audio analysis with transcription and metadata"""
```

**Key Methods:**
- `extract_audio()` - извлекает аудиодорожку из видео в WAV формат
- `transcribe()` - транскрибирует речь с временными метками и определением языка
- `detect_language()` - автоматически определяет язык речи
- `analyze_audio()` - полный анализ аудио: транскрипция + метаданные

**Supported Languages:**
- Русский (Russian)
- Украинский (Ukrainian)
- Белорусский (Belarusian)
- Польский (Polish)
- Китайский (Chinese - Mandarin, Cantonese)
- Японский (Japanese)
- Английский (English)
- 90+ других языков через Whisper

**Whisper Model Sizes:**
- `tiny` - быстрый, менее точный
- `base` - баланс скорости и точности (по умолчанию)
- `small` - хорошая точность
- `medium` - высокая точность
- `large` - максимальная точность, медленный

### 4. MetadataExtractor

**Responsibility:** Извлечение метаданных из видеофайла

**Interface:**
```python
class MetadataExtractor:
    def __init__(self, video_path: str):
        """Initialize with video path"""
        
    def extract_metadata(self) -> Dict[str, Any]:
        """Extract all available metadata"""
        
    def get_technical_info(self) -> Dict[str, Any]:
        """Get technical video information"""
        
    def get_embedded_info(self) -> Dict[str, Any]:
        """Get embedded title, description, tags if available"""
```

**Key Methods:**
- `extract_metadata()` - извлекает все доступные метаданные
- `get_technical_info()` - технические параметры (кодек, битрейт, и т.д.)
- `get_embedded_info()` - встроенные описания, теги, информация об авторе

### 5. ContentSummarizer

**Responsibility:** Объединение всех результатов анализа в связное описание

**Interface:**
```python
class ContentSummarizer:
    def __init__(self, api_key: str, model: str = "gpt-4"):
        """Initialize with OpenAI API key"""
        
    def summarize(self, visual_data: List[Dict], 
                 audio_data: Dict, 
                 metadata: Dict) -> str:
        """Generate comprehensive summary from all analysis results"""
        
    def generate_timeline(self, visual_data: List[Dict], 
                         audio_data: Dict) -> str:
        """Create chronological timeline of events"""
        
    def extract_key_points(self, summary: str) -> List[str]:
        """Extract main points and topics"""
```

**Key Methods:**
- `summarize()` - создает связное описание, объединяя визуальный и аудио анализ
- `generate_timeline()` - создает хронологическую временную шкалу событий
- `extract_key_points()` - извлекает ключевые моменты и темы видео

### 6. VideoAnalyzer (Main Orchestrator)

**Responsibility:** Координация всех компонентов и управление процессом анализа

**Interface:**
```python
class VideoAnalyzer:
    def __init__(self, config: Dict[str, Any]):
        """Initialize with configuration"""
        
    def analyze(self, video_path: str, 
               output_path: Optional[str] = None,
               detailed: bool = False) -> str:
        """Perform complete video analysis"""
        
    def save_report(self, report: str, output_path: str) -> None:
        """Save analysis report to text file"""
```

**Key Methods:**
- `analyze()` - выполняет полный анализ видео
- `save_report()` - сохраняет отчет в текстовый файл

## Data Models

### VideoInfo
```python
@dataclass
class VideoInfo:
    path: str
    duration: float  # seconds
    fps: float
    width: int
    height: int
    codec: str
    bitrate: int
    file_size: int  # bytes
```

### FrameAnalysis
```python
@dataclass
class FrameAnalysis:
    timestamp: float  # seconds
    frame_number: int
    description: str
    objects_detected: List[str]
    scene_type: str
    confidence: float
```

### AudioTranscription
```python
@dataclass
class AudioTranscription:
    text: str
    language: str
    segments: List[TranscriptionSegment]
    
@dataclass
class TranscriptionSegment:
    start: float  # seconds
    end: float
    text: str
    language: str
```

### AnalysisReport
```python
@dataclass
class AnalysisReport:
    video_info: VideoInfo
    metadata: Dict[str, Any]
    visual_analysis: List[FrameAnalysis]
    audio_transcription: AudioTranscription
    summary: str
    key_points: List[str]
    timeline: str
    generated_at: datetime
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Video File Validation

*For any* file path with a supported extension (mp4, avi, mov, mkv, webm) that points to an existing accessible file, validation should succeed and return True; for any file path with an unsupported extension or non-existent file, validation should fail with a descriptive error message.

**Validates: Requirements 1.1, 1.2, 1.3**

### Property 2: Metadata Extraction Completeness

*For any* valid video file, extracting metadata should return a dictionary containing all required fields (duration, resolution, frame_rate, codec) with non-null values.

**Validates: Requirements 1.4**

### Property 3: Keyframe Extraction Consistency

*For any* video with duration D seconds and sampling interval I seconds, the number of extracted keyframes should be approximately D/I (±1 frame to account for rounding and end-of-video handling).

**Validates: Requirements 2.1**

### Property 4: Visual Description Generation

*For any* extracted video frame, the visual analyzer should generate a non-empty text description.

**Validates: Requirements 2.3**

### Property 5: Audio Extraction Duration Preservation

*For any* video file with an audio track, extracting the audio and measuring its duration should yield the same duration as the original video (within 0.1 seconds tolerance).

**Validates: Requirements 3.1**

### Property 6: Speech Transcription Non-Empty

*For any* audio file containing detectable speech, transcription should produce a non-empty text result.

**Validates: Requirements 3.2**

### Property 7: Multilingual Language Detection

*For any* audio file containing speech in a supported language (Russian, Ukrainian, Belarusian, Polish, Chinese, Japanese, English, etc.), the audio analyzer should correctly detect the language and include it in the transcription output.

**Validates: Requirements 3.3, 3.1.1, 3.1.2, 3.1.3, 3.1.4, 3.1.5, 3.1.6, 3.1.7, 3.1.8, 3.1.10**

### Property 8: Timestamp Chronological Ordering

*For any* list of FrameAnalysis or TranscriptionSegment objects generated by the system, the timestamps should be in strictly non-decreasing order (each timestamp >= previous timestamp).

**Validates: Requirements 4.2**

### Property 9: Summary Generation

*For any* completed visual and audio analysis with non-empty results, the content summarizer should generate a non-empty summary text.

**Validates: Requirements 4.1**

### Property 10: Graceful Metadata Handling

*For any* video file where metadata extraction fails or returns no embedded information, the system should continue processing without throwing exceptions and complete the analysis with available data.

**Validates: Requirements 5.4, 7.3**

### Property 11: Report Structure Completeness

*For any* completed analysis, the generated report should contain all required sections (video info, metadata, visual analysis, audio transcription, summary) with appropriate headers and non-empty content where data is available.

**Validates: Requirements 6.1, 6.2**

### Property 12: Report File Creation with UTF-8 Encoding

*For any* completed analysis saved to a file path, a .txt file should be created at that path with non-zero size and UTF-8 encoding that can be read back without encoding errors.

**Validates: Requirements 6.3, 6.5**

### Property 13: File Conflict Handling

*For any* save operation where the output file already exists, the system should either overwrite the file (if configured) or create a new file with a unique name, based on the configuration setting.

**Validates: Requirements 6.4**

### Property 14: Progress Reporting for All Stages

*For any* video analysis operation, progress updates should be emitted for each major stage (loading, visual analysis, audio analysis, summarization) before that stage completes.

**Validates: Requirements 7.1, 7.5**

### Property 15: Error Logging with Context

*For any* error that occurs during processing, an error log entry should be created containing the error message and contextual information (component name, timestamp, input parameters).

**Validates: Requirements 7.2**

### Property 16: Frame Sampling Rate Respect

*For any* analysis with a user-specified frame sampling rate R seconds, the actual average interval between extracted frames should be within 10% of R.

**Validates: Requirements 8.3**

### Property 17: Configuration Mode Frame Count

*For any* video analyzed in detailed mode versus quick mode, detailed mode should extract at least 2x more frames than quick mode for the same video.

**Validates: Requirements 8.1, 8.2**

### Property 18: API Key Configuration Loading

*For any* system initialization, if an OpenAI API key is required, it should be successfully loaded from either the configuration file or environment variables, or raise a clear configuration error if not found.

**Validates: Requirements 8.5**

## Error Handling

### Error Categories

**1. Input Validation Errors:**
- File not found
- Unsupported file format
- Corrupted video file
- Insufficient permissions

**Strategy:** Fail fast with descriptive error messages. Return error details to user immediately.

**2. Processing Errors:**
- Frame extraction failure
- Audio extraction failure
- Model inference errors
- Out of memory errors

**Strategy:** Log error, attempt to continue with partial results. Save what was successfully analyzed.

**3. API Errors:**
- OpenAI API rate limits
- Network connectivity issues
- Invalid API keys

**Strategy:** Retry with exponential backoff (max 3 attempts). Fall back to local summarization if API unavailable.

**4. Output Errors:**
- Cannot write to output file
- Disk space exhausted

**Strategy:** Attempt alternative output location. Display results to console if file write fails.

### Error Handling Implementation

```python
class AnalysisError(Exception):
    """Base exception for analysis errors"""
    pass

class VideoLoadError(AnalysisError):
    """Error loading or validating video"""
    pass

class ProcessingError(AnalysisError):
    """Error during analysis processing"""
    pass

class APIError(AnalysisError):
    """Error calling external API"""
    pass
```

**Error Recovery:**
- All components implement try-except blocks
- Partial results are preserved
- Detailed error logging with context
- User-friendly error messages

## Testing Strategy

### Unit Testing

**Framework:** `pytest`

**Test Coverage:**
- VideoLoader: file validation, metadata extraction
- VisualAnalyzer: frame extraction, description generation
- AudioAnalyzer: audio extraction, transcription
- MetadataExtractor: metadata parsing
- ContentSummarizer: text generation
- Error handling for each component

**Example Unit Tests:**
- Test VideoLoader with valid/invalid file paths
- Test VisualAnalyzer with sample frames
- Test AudioAnalyzer with short audio clips in different languages
- Test error handling with corrupted files

### Property-Based Testing

**Framework:** `hypothesis`

**Configuration:** Minimum 100 iterations per property test

**Test Properties:**
- Property 1: Video file validation (test with random file paths and extensions)
- Property 2: Keyframe extraction consistency (test with various durations and intervals)
- Property 3: Audio extraction preservation (test with different video formats)
- Property 4: Multilingual transcription (test with audio in different languages)
- Property 5: Timestamp ordering (test with generated frame/segment lists)
- Property 6: Report file creation (test with various output paths)
- Property 9: Configuration parameter respect (test with different sampling rates)

**Test Data Generation:**
- Generate synthetic video metadata
- Create test videos with known properties
- Generate audio samples in multiple languages
- Create edge cases (empty files, very long videos, etc.)

### Integration Testing

**Test Scenarios:**
- End-to-end analysis of sample videos
- Multi-language video processing
- Large file handling (>1GB videos)
- Network failure scenarios (API unavailable)
- Concurrent analysis of multiple videos

### Manual Testing

**Test Cases:**
- Real-world videos from YouTube, social media
- Videos in Russian, Ukrainian, Polish, Chinese, Japanese
- Videos with complex scenes and multiple speakers
- Videos with poor audio quality
- Videos with unusual formats or codecs

## Performance Considerations

**Optimization Strategies:**

1. **Frame Sampling:** Extract only necessary keyframes (default: every 2 seconds)
2. **Model Selection:** Use appropriate Whisper model size based on accuracy needs
3. **Batch Processing:** Process multiple frames in batches for GPU efficiency
4. **Caching:** Cache model weights to avoid reloading
5. **Parallel Processing:** Process visual and audio analysis concurrently
6. **Memory Management:** Release video capture objects after use

**Expected Performance:**
- 10-minute video: ~5-10 minutes processing time (with base Whisper model)
- Memory usage: ~2-4GB (depends on model size)
- GPU acceleration: 3-5x speedup for visual and audio models

## Configuration

**Configuration File:** `config.yaml`

```yaml
video:
  supported_formats: [mp4, avi, mov, mkv, webm]
  frame_sampling_rate: 2.0  # seconds

visual:
  model: "Salesforce/blip2-opt-2.7b"
  device: "cuda"  # or "cpu"
  batch_size: 4

audio:
  whisper_model: "base"  # tiny, base, small, medium, large
  device: "cuda"
  language: null  # auto-detect if null

summarization:
  model: "gpt-4"
  max_tokens: 2000
  temperature: 0.7

output:
  format: "txt"
  encoding: "utf-8"
  overwrite: false  # create unique filename if exists

logging:
  level: "INFO"
  file: "video_analyzer.log"
```

**Environment Variables:**
```
OPENAI_API_KEY=your_api_key_here
```

## Deployment

**Requirements:**
- Python 3.9+
- FFmpeg installed on system
- CUDA-capable GPU (optional, for acceleration)
- 8GB+ RAM recommended
- OpenAI API key (for summarization)

**Installation:**
```bash
pip install -r requirements.txt
```

**Usage:**
```bash
python video_analyzer.py --video path/to/video.mp4 --output report.txt --detailed
```

**Command-line Arguments:**
- `--video`: Path to video file (required)
- `--output`: Output report path (optional, default: auto-generated)
- `--detailed`: Enable detailed analysis mode (more frames, deeper descriptions)
- `--config`: Path to configuration file (optional)
- `--language`: Force specific language for transcription (optional)
