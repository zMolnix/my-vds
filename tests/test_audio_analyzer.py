"""
Tests for AudioAnalyzer component.

This module contains unit tests for the AudioAnalyzer class to verify
audio extraction, speech transcription, and language detection functionality.
"""

import pytest
import os
import tempfile
from unittest.mock import patch, MagicMock, mock_open
from src.audio_analyzer import AudioAnalyzer, AudioAnalysisError, TranscriptionSegment, AudioTranscription


class TestAudioAnalyzer:
    """Test cases for AudioAnalyzer class."""
    
    @patch('src.audio_analyzer.whisper.load_model')
    def test_init_success(self, mock_load_model):
        """Test successful AudioAnalyzer initialization."""
        mock_model = MagicMock()
        mock_load_model.return_value = mock_model
        
        analyzer = AudioAnalyzer()
        
        assert analyzer.model_size == "base"
        assert analyzer.device == "cpu"
        assert analyzer.model is mock_model
        mock_load_model.assert_called_once_with("base", device="cpu")
        
    @patch('src.audio_analyzer.whisper.load_model')
    def test_init_custom_params(self, mock_load_model):
        """Test AudioAnalyzer initialization with custom parameters."""
        mock_model = MagicMock()
        mock_load_model.return_value = mock_model
        
        analyzer = AudioAnalyzer(model_size="large", device="cuda")
        
        assert analyzer.model_size == "large"
        assert analyzer.device == "cuda"
        mock_load_model.assert_called_once_with("large", device="cuda")
        
    @patch('src.audio_analyzer.whisper.load_model')
    def test_init_model_load_failure(self, mock_load_model):
        """Test AudioAnalyzer initialization failure."""
        mock_load_model.side_effect = Exception("Model not found")
        
        with pytest.raises(AudioAnalysisError, match="Failed to load Whisper model"):
            AudioAnalyzer()
            
    @patch('src.audio_analyzer.ffmpeg')
    @patch('src.audio_analyzer.tempfile.mkstemp')
    @patch('src.audio_analyzer.os.path.exists')
    @patch('src.audio_analyzer.os.close')
    def test_extract_audio_success(self, mock_close, mock_exists, mock_mkstemp, mock_ffmpeg):
        """Test successful audio extraction."""
        # Mock temporary file creation
        mock_mkstemp.return_value = (123, "/tmp/audio.wav")
        mock_exists.return_value = True
        
        # Mock ffmpeg chain
        mock_input = MagicMock()
        mock_output = MagicMock()
        mock_overwrite = MagicMock()
        
        mock_ffmpeg.input.return_value = mock_input
        mock_input.output.return_value = mock_output
        mock_output.overwrite_output.return_value = mock_overwrite
        mock_overwrite.run.return_value = None
        
        with patch('src.audio_analyzer.whisper.load_model'):
            analyzer = AudioAnalyzer()
            
        result_path = analyzer.extract_audio("test_video.mp4")
        
        assert result_path == "/tmp/audio.wav"
        mock_close.assert_called_once_with(123)
        mock_ffmpeg.input.assert_called_once_with("test_video.mp4")
        mock_overwrite.run.assert_called_once()
        
    @patch('src.audio_analyzer.ffmpeg')
    @patch('src.audio_analyzer.os.path.exists')
    def test_extract_audio_with_output_path(self, mock_exists, mock_ffmpeg):
        """Test audio extraction with specified output path."""
        mock_exists.return_value = True
        
        # Mock ffmpeg chain
        mock_input = MagicMock()
        mock_output = MagicMock()
        mock_overwrite = MagicMock()
        
        mock_ffmpeg.input.return_value = mock_input
        mock_input.output.return_value = mock_output
        mock_output.overwrite_output.return_value = mock_overwrite
        mock_overwrite.run.return_value = None
        
        with patch('src.audio_analyzer.whisper.load_model'):
            analyzer = AudioAnalyzer()
            
        result_path = analyzer.extract_audio("test_video.mp4", "custom_audio.wav")
        
        assert result_path == "custom_audio.wav"
        mock_ffmpeg.input.assert_called_once_with("test_video.mp4")
        
    @patch('src.audio_analyzer.ffmpeg')
    @patch('src.audio_analyzer.tempfile.mkstemp')
    @patch('src.audio_analyzer.os.path.exists')
    @patch('src.audio_analyzer.os.close')
    def test_extract_audio_ffmpeg_error(self, mock_close, mock_exists, mock_mkstemp, mock_ffmpeg):
        """Test audio extraction with ffmpeg error."""
        mock_mkstemp.return_value = (123, "/tmp/audio.wav")
        mock_exists.return_value = False  # File not created
        
        # Mock ffmpeg error
        class MockFFmpegError(Exception):
            def __init__(self, message):
                super().__init__(message)
                self.stderr = b"FFmpeg error message"
        
        mock_ffmpeg.Error = MockFFmpegError
        
        mock_input = MagicMock()
        mock_output = MagicMock()
        mock_overwrite = MagicMock()
        
        mock_ffmpeg.input.return_value = mock_input
        mock_input.output.return_value = mock_output
        mock_output.overwrite_output.return_value = mock_overwrite
        mock_overwrite.run.side_effect = MockFFmpegError("FFmpeg failed")
        
        with patch('src.audio_analyzer.whisper.load_model'):
            analyzer = AudioAnalyzer()
            
        with pytest.raises(AudioAnalysisError, match="FFmpeg error during audio extraction"):
            analyzer.extract_audio("test_video.mp4")
            
    def test_transcribe_success(self):
        """Test successful audio transcription."""
        # Mock Whisper model
        mock_model = MagicMock()
        mock_transcription_result = {
            'text': 'Hello world, this is a test.',
            'language': 'en',
            'segments': [
                {
                    'start': 0.0,
                    'end': 2.5,
                    'text': 'Hello world,',
                },
                {
                    'start': 2.5,
                    'end': 5.0,
                    'text': ' this is a test.',
                }
            ]
        }
        mock_model.transcribe.return_value = mock_transcription_result
        
        with patch('src.audio_analyzer.whisper.load_model') as mock_load:
            mock_load.return_value = mock_model
            analyzer = AudioAnalyzer()
            
        result = analyzer.transcribe("test_audio.wav")
        
        assert result['text'] == 'Hello world, this is a test.'
        assert result['language'] == 'en'
        assert len(result['segments']) == 2
        assert result['segments'][0]['start'] == 0.0
        assert result['segments'][0]['end'] == 2.5
        assert result['segments'][0]['text'] == 'Hello world,'
        assert result['segments'][0]['language'] == 'en'
        
        mock_model.transcribe.assert_called_once_with(
            "test_audio.wav",
            language=None,
            word_timestamps=True,
            verbose=False
        )
        
    def test_transcribe_with_language(self):
        """Test audio transcription with specified language."""
        mock_model = MagicMock()
        mock_transcription_result = {
            'text': 'Привет мир',
            'language': 'ru',
            'segments': []
        }
        mock_model.transcribe.return_value = mock_transcription_result
        
        with patch('src.audio_analyzer.whisper.load_model') as mock_load:
            mock_load.return_value = mock_model
            analyzer = AudioAnalyzer()
            
        result = analyzer.transcribe("test_audio.wav", language="ru")
        
        assert result['language'] == 'ru'
        mock_model.transcribe.assert_called_once_with(
            "test_audio.wav",
            language="ru",
            word_timestamps=True,
            verbose=False
        )
        
    def test_transcribe_failure(self):
        """Test transcription failure."""
        mock_model = MagicMock()
        mock_model.transcribe.side_effect = Exception("Transcription failed")
        
        with patch('src.audio_analyzer.whisper.load_model') as mock_load:
            mock_load.return_value = mock_model
            analyzer = AudioAnalyzer()
            
        with pytest.raises(AudioAnalysisError, match="Failed to transcribe audio"):
            analyzer.transcribe("test_audio.wav")
            
    @patch('src.audio_analyzer.whisper.load_audio')
    @patch('src.audio_analyzer.whisper.pad_or_trim')
    @patch('src.audio_analyzer.whisper.log_mel_spectrogram')
    def test_detect_language_success(self, mock_log_mel, mock_pad_trim, mock_load_audio):
        """Test successful language detection."""
        # Mock audio processing
        mock_audio = MagicMock()
        mock_load_audio.return_value = mock_audio
        mock_pad_trim.return_value = mock_audio
        
        mock_mel = MagicMock()
        mock_mel.to.return_value = mock_mel
        mock_log_mel.return_value = mock_mel
        
        # Mock Whisper model
        mock_model = MagicMock()
        mock_model.device = "cpu"
        mock_model.detect_language.return_value = (None, {'en': 0.8, 'ru': 0.2})
        
        with patch('src.audio_analyzer.whisper.load_model') as mock_load:
            mock_load.return_value = mock_model
            analyzer = AudioAnalyzer()
            
        language = analyzer.detect_language("test_audio.wav")
        
        assert language == 'en'
        mock_load_audio.assert_called_once_with("test_audio.wav")
        mock_pad_trim.assert_called_once_with(mock_audio)
        mock_log_mel.assert_called_once_with(mock_audio)
        mock_model.detect_language.assert_called_once_with(mock_mel)
        
    def test_detect_language_failure(self):
        """Test language detection failure."""
        mock_model = MagicMock()
        
        with patch('src.audio_analyzer.whisper.load_model') as mock_load, \
             patch('src.audio_analyzer.whisper.load_audio') as mock_load_audio:
            mock_load.return_value = mock_model
            mock_load_audio.side_effect = Exception("Audio loading failed")
            analyzer = AudioAnalyzer()
            
        with pytest.raises(AudioAnalysisError, match="Failed to detect language"):
            analyzer.detect_language("test_audio.wav")
            
    @patch.object(AudioAnalyzer, 'extract_audio')
    @patch.object(AudioAnalyzer, 'detect_language')
    @patch.object(AudioAnalyzer, 'transcribe')
    @patch('src.audio_analyzer.os.path.exists')
    @patch('src.audio_analyzer.os.unlink')
    def test_analyze_audio_success(self, mock_unlink, mock_exists, mock_transcribe, 
                                  mock_detect_lang, mock_extract):
        """Test successful complete audio analysis."""
        # Mock method returns
        mock_extract.return_value = "/tmp/temp_audio.wav"
        mock_detect_lang.return_value = "en"
        mock_transcribe.return_value = {
            'text': 'Hello world',
            'language': 'en',
            'segments': [{'start': 0.0, 'end': 2.0, 'text': 'Hello world'}]
        }
        mock_exists.return_value = True
        
        with patch('src.audio_analyzer.whisper.load_model'):
            analyzer = AudioAnalyzer()
            
        result = analyzer.analyze_audio("test_video.mp4")
        
        assert result['video_path'] == "test_video.mp4"
        assert result['audio_path'] == "/tmp/temp_audio.wav"
        assert result['detected_language'] == "en"
        assert result['has_speech'] is True
        assert result['segment_count'] == 1
        
        mock_extract.assert_called_once_with("test_video.mp4")
        mock_detect_lang.assert_called_once_with("/tmp/temp_audio.wav")
        mock_transcribe.assert_called_once_with("/tmp/temp_audio.wav", language="en")
        mock_unlink.assert_called_once_with("/tmp/temp_audio.wav")
        
    @patch.object(AudioAnalyzer, 'extract_audio')
    @patch.object(AudioAnalyzer, 'detect_language')
    @patch.object(AudioAnalyzer, 'transcribe')
    @patch('src.audio_analyzer.os.path.exists')
    @patch('src.audio_analyzer.os.unlink')
    def test_analyze_audio_no_speech(self, mock_unlink, mock_exists, mock_transcribe, 
                                    mock_detect_lang, mock_extract):
        """Test audio analysis with no speech detected."""
        mock_extract.return_value = "/tmp/temp_audio.wav"
        mock_detect_lang.return_value = "en"
        mock_transcribe.return_value = {
            'text': '',  # Empty transcription
            'language': 'en',
            'segments': []
        }
        mock_exists.return_value = True
        
        with patch('src.audio_analyzer.whisper.load_model'):
            analyzer = AudioAnalyzer()
            
        result = analyzer.analyze_audio("test_video.mp4")
        
        assert result['has_speech'] is False
        assert result['segment_count'] == 0
        
    @patch.object(AudioAnalyzer, 'extract_audio')
    def test_analyze_audio_extraction_failure(self, mock_extract):
        """Test audio analysis when extraction fails."""
        mock_extract.side_effect = AudioAnalysisError("Extraction failed")
        
        with patch('src.audio_analyzer.whisper.load_model'):
            analyzer = AudioAnalyzer()
            
        with pytest.raises(AudioAnalysisError, match="Failed to analyze audio"):
            analyzer.analyze_audio("test_video.mp4")


class TestTranscriptionSegment:
    """Test cases for TranscriptionSegment class."""
    
    def test_init(self):
        """Test TranscriptionSegment initialization."""
        segment = TranscriptionSegment(0.0, 5.0, "Hello world", "en")
        
        assert segment.start == 0.0
        assert segment.end == 5.0
        assert segment.text == "Hello world"
        assert segment.language == "en"
        
    def test_repr(self):
        """Test TranscriptionSegment string representation."""
        segment = TranscriptionSegment(0.0, 5.0, "Hello world", "en")
        repr_str = repr(segment)
        
        assert "TranscriptionSegment" in repr_str
        assert "start=0.0" in repr_str
        assert "end=5.0" in repr_str
        assert "Hello world" in repr_str
        assert "language='en'" in repr_str


class TestAudioTranscription:
    """Test cases for AudioTranscription class."""
    
    def test_init(self):
        """Test AudioTranscription initialization."""
        segments = [
            TranscriptionSegment(0.0, 2.0, "Hello", "en"),
            TranscriptionSegment(2.0, 4.0, "world", "en")
        ]
        transcription = AudioTranscription("Hello world", "en", segments)
        
        assert transcription.text == "Hello world"
        assert transcription.language == "en"
        assert len(transcription.segments) == 2
        
    def test_repr(self):
        """Test AudioTranscription string representation."""
        segments = [TranscriptionSegment(0.0, 2.0, "Hello", "en")]
        transcription = AudioTranscription("Hello world", "en", segments)
        repr_str = repr(transcription)
        
        assert "AudioTranscription" in repr_str
        assert "language='en'" in repr_str
        assert "segments=1" in repr_str
        assert "text_length=11" in repr_str