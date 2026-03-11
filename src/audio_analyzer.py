"""
AudioAnalyzer component for analyzing audio content in video files.

This module provides the AudioAnalyzer class that handles audio extraction,
speech transcription using Whisper, and multilingual language detection.
"""

import os
import tempfile
import logging
from typing import Dict, Any, Optional, List
import whisper
import ffmpeg

logger = logging.getLogger(__name__)


class AudioAnalysisError(Exception):
    """Exception raised when audio analysis fails."""
    pass


class AudioAnalyzer:
    """
    AudioAnalyzer handles audio extraction and speech transcription.
    
    This class provides methods to extract audio from video files,
    transcribe speech using OpenAI Whisper model with multilingual support,
    and detect spoken languages automatically.
    """
    
    def __init__(self, model_size: str = "base", device: str = "cpu"):
        """
        Initialize AudioAnalyzer with Whisper model.
        
        Args:
            model_size (str): Whisper model size ("tiny", "base", "small", "medium", "large")
            device (str): Device to run model on ("cpu" or "cuda")
        """
        self.model_size = model_size
        self.device = device
        self.model = None
        self._load_model()
        
    def _load_model(self):
        """Load Whisper model."""
        try:
            logger.info(f"Loading Whisper model: {self.model_size}")
            self.model = whisper.load_model(self.model_size, device=self.device)
            logger.info("Whisper model loaded successfully")
        except Exception as e:
            error_msg = f"Failed to load Whisper model {self.model_size}: {e}"
            logger.error(error_msg)
            raise AudioAnalysisError(error_msg)
            
    def extract_audio(self, video_path: str, output_path: Optional[str] = None) -> str:
        """
        Extract audio track from video file using ffmpeg.
        
        Args:
            video_path (str): Path to input video file
            output_path (str, optional): Path for output audio file. If None, creates temp file.
            
        Returns:
            str: Path to extracted audio file
            
        Raises:
            AudioAnalysisError: If audio extraction fails
        """
        try:
            if output_path is None:
                # Create temporary file for audio
                temp_fd, output_path = tempfile.mkstemp(suffix=".wav")
                os.close(temp_fd)  # Close file descriptor, keep the path
                
            logger.info(f"Extracting audio from {video_path} to {output_path}")
            
            # Use ffmpeg to extract audio
            (
                ffmpeg
                .input(video_path)
                .output(output_path, acodec='pcm_s16le', ac=1, ar='16000')
                .overwrite_output()
                .run(capture_stdout=True, capture_stderr=True)
            )
            
            # Verify output file was created
            if not os.path.exists(output_path):
                raise AudioAnalysisError(f"Audio extraction failed: output file not created")
                
            logger.info(f"Audio extracted successfully to {output_path}")
            return output_path
            
        except ffmpeg.Error as e:
            error_msg = f"FFmpeg error during audio extraction: {e.stderr.decode() if e.stderr else str(e)}"
            logger.error(error_msg)
            raise AudioAnalysisError(error_msg)
        except Exception as e:
            error_msg = f"Unexpected error during audio extraction: {e}"
            logger.error(error_msg)
            raise AudioAnalysisError(error_msg)
            
    def transcribe(self, audio_path: str, language: Optional[str] = None) -> Dict[str, Any]:
        """
        Transcribe audio to text using Whisper with timestamps.
        
        Args:
            audio_path (str): Path to audio file
            language (str, optional): Language code (e.g., 'ru', 'en'). If None, auto-detect.
            
        Returns:
            Dict[str, Any]: Transcription result with text, language, and segments
            
        Raises:
            AudioAnalysisError: If transcription fails
        """
        try:
            logger.info(f"Transcribing audio: {audio_path}")
            
            # Transcribe with Whisper
            result = self.model.transcribe(
                audio_path,
                language=language,
                word_timestamps=True,
                verbose=False
            )
            
            # Extract segments with timestamps
            segments = []
            for segment in result.get('segments', []):
                segments.append({
                    'start': segment.get('start', 0.0),
                    'end': segment.get('end', 0.0),
                    'text': segment.get('text', '').strip(),
                    'language': result.get('language', 'unknown')
                })
                
            transcription_result = {
                'text': result.get('text', '').strip(),
                'language': result.get('language', 'unknown'),
                'segments': segments
            }
            
            logger.info(f"Transcription completed. Language: {transcription_result['language']}")
            return transcription_result
            
        except Exception as e:
            error_msg = f"Failed to transcribe audio {audio_path}: {e}"
            logger.error(error_msg)
            raise AudioAnalysisError(error_msg)
            
    def detect_language(self, audio_path: str) -> str:
        """
        Auto-detect spoken language in audio file.
        
        Args:
            audio_path (str): Path to audio file
            
        Returns:
            str: Detected language code (e.g., 'ru', 'en', 'uk')
            
        Raises:
            AudioAnalysisError: If language detection fails
        """
        try:
            logger.info(f"Detecting language in audio: {audio_path}")
            
            # Load audio and detect language
            audio = whisper.load_audio(audio_path)
            audio = whisper.pad_or_trim(audio)
            
            # Make log-Mel spectrogram and move to the same device as the model
            mel = whisper.log_mel_spectrogram(audio).to(self.model.device)
            
            # Detect the spoken language
            _, probs = self.model.detect_language(mel)
            detected_language = max(probs, key=probs.get)
            
            logger.info(f"Detected language: {detected_language} (confidence: {probs[detected_language]:.2f})")
            return detected_language
            
        except Exception as e:
            error_msg = f"Failed to detect language in {audio_path}: {e}"
            logger.error(error_msg)
            raise AudioAnalysisError(error_msg)
            
    def analyze_audio(self, video_path: str) -> Dict[str, Any]:
        """
        Complete audio analysis: extraction, transcription, and language detection.
        
        Args:
            video_path (str): Path to video file
            
        Returns:
            Dict[str, Any]: Complete audio analysis results
            
        Raises:
            AudioAnalysisError: If audio analysis fails
        """
        temp_audio_path = None
        try:
            logger.info(f"Starting audio analysis for: {video_path}")
            
            # Extract audio from video
            temp_audio_path = self.extract_audio(video_path)
            
            # Detect language first
            detected_language = self.detect_language(temp_audio_path)
            
            # Transcribe with detected language
            transcription = self.transcribe(temp_audio_path, language=detected_language)
            
            # Combine results
            analysis_result = {
                'video_path': video_path,
                'audio_path': temp_audio_path,
                'detected_language': detected_language,
                'transcription': transcription,
                'has_speech': len(transcription['text'].strip()) > 0,
                'segment_count': len(transcription['segments'])
            }
            
            logger.info(f"Audio analysis completed. Language: {detected_language}, "
                       f"Speech detected: {analysis_result['has_speech']}")
            
            return analysis_result
            
        except Exception as e:
            error_msg = f"Failed to analyze audio for {video_path}: {e}"
            logger.error(error_msg)
            raise AudioAnalysisError(error_msg)
        finally:
            # Clean up temporary audio file
            if temp_audio_path and os.path.exists(temp_audio_path):
                try:
                    os.unlink(temp_audio_path)
                    logger.debug(f"Cleaned up temporary audio file: {temp_audio_path}")
                except Exception as e:
                    logger.warning(f"Failed to clean up temporary file {temp_audio_path}: {e}")


class TranscriptionSegment:
    """Data class for transcription segments."""
    
    def __init__(self, start: float, end: float, text: str, language: str):
        """
        Initialize transcription segment.
        
        Args:
            start (float): Start time in seconds
            end (float): End time in seconds
            text (str): Transcribed text
            language (str): Language code
        """
        self.start = start
        self.end = end
        self.text = text
        self.language = language
        
    def __repr__(self):
        return f"TranscriptionSegment(start={self.start}, end={self.end}, text='{self.text[:50]}...', language='{self.language}')"


class AudioTranscription:
    """Data class for complete audio transcription."""
    
    def __init__(self, text: str, language: str, segments: List[TranscriptionSegment]):
        """
        Initialize audio transcription.
        
        Args:
            text (str): Complete transcribed text
            language (str): Detected language code
            segments (List[TranscriptionSegment]): List of transcription segments
        """
        self.text = text
        self.language = language
        self.segments = segments
        
    def __repr__(self):
        return f"AudioTranscription(language='{self.language}', segments={len(self.segments)}, text_length={len(self.text)})"