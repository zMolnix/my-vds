"""
Tests for data models.

This module contains unit tests for all data model classes to verify
their functionality, validation, and properties.
"""

import pytest
from datetime import datetime
from src.data_models import (
    VideoInfo, FrameAnalysis, TranscriptionSegment, 
    AudioTranscription, AnalysisReport
)


class TestVideoInfo:
    """Test cases for VideoInfo data model."""
    
    def test_init_valid(self):
        """Test VideoInfo initialization with valid data."""
        video_info = VideoInfo(
            path="test.mp4",
            duration=120.5,
            fps=30.0,
            width=1920,
            height=1080,
            codec="h264",
            bitrate=5000000,
            file_size=75000000
        )
        
        assert video_info.path == "test.mp4"
        assert video_info.duration == 120.5
        assert video_info.fps == 30.0
        assert video_info.width == 1920
        assert video_info.height == 1080
        assert video_info.codec == "h264"
        assert video_info.bitrate == 5000000
        assert video_info.file_size == 75000000
        
    def test_validation_negative_duration(self):
        """Test VideoInfo validation with negative duration."""
        with pytest.raises(ValueError, match="Duration cannot be negative"):
            VideoInfo(
                path="test.mp4", duration=-10.0, fps=30.0,
                width=1920, height=1080, codec="h264",
                bitrate=5000000, file_size=75000000
            )
            
    def test_validation_negative_fps(self):
        """Test VideoInfo validation with negative FPS."""
        with pytest.raises(ValueError, match="FPS cannot be negative"):
            VideoInfo(
                path="test.mp4", duration=120.0, fps=-30.0,
                width=1920, height=1080, codec="h264",
                bitrate=5000000, file_size=75000000
            )
            
    def test_validation_negative_dimensions(self):
        """Test VideoInfo validation with negative dimensions."""
        with pytest.raises(ValueError, match="Width and height cannot be negative"):
            VideoInfo(
                path="test.mp4", duration=120.0, fps=30.0,
                width=-1920, height=1080, codec="h264",
                bitrate=5000000, file_size=75000000
            )
            
    def test_validation_negative_file_size(self):
        """Test VideoInfo validation with negative file size."""
        with pytest.raises(ValueError, match="File size cannot be negative"):
            VideoInfo(
                path="test.mp4", duration=120.0, fps=30.0,
                width=1920, height=1080, codec="h264",
                bitrate=5000000, file_size=-75000000
            )
            
    def test_resolution_string(self):
        """Test resolution string property."""
        video_info = VideoInfo(
            path="test.mp4", duration=120.0, fps=30.0,
            width=1920, height=1080, codec="h264",
            bitrate=5000000, file_size=75000000
        )
        
        assert video_info.resolution_string == "1920x1080"
        
    def test_duration_formatted(self):
        """Test duration formatted property."""
        video_info = VideoInfo(
            path="test.mp4", duration=125.0, fps=30.0,  # 2:05
            width=1920, height=1080, codec="h264",
            bitrate=5000000, file_size=75000000
        )
        
        assert video_info.duration_formatted == "02:05"
        
    def test_file_size_mb(self):
        """Test file size in MB property."""
        video_info = VideoInfo(
            path="test.mp4", duration=120.0, fps=30.0,
            width=1920, height=1080, codec="h264",
            bitrate=5000000, file_size=10485760  # 10 MB
        )
        
        assert video_info.file_size_mb == 10.0


class TestFrameAnalysis:
    """Test cases for FrameAnalysis data model."""
    
    def test_init_valid(self):
        """Test FrameAnalysis initialization with valid data."""
        frame = FrameAnalysis(
            timestamp=30.5,
            frame_number=915,
            description="A person speaking to camera",
            objects_detected=["person", "microphone"],
            scene_type="interview",
            confidence=0.85,
            scene_change=True
        )
        
        assert frame.timestamp == 30.5
        assert frame.frame_number == 915
        assert frame.description == "A person speaking to camera"
        assert frame.objects_detected == ["person", "microphone"]
        assert frame.scene_type == "interview"
        assert frame.confidence == 0.85
        assert frame.scene_change is True
        
    def test_init_defaults(self):
        """Test FrameAnalysis initialization with default values."""
        frame = FrameAnalysis(
            timestamp=10.0,
            frame_number=300,
            description="Test frame"
        )
        
        assert frame.objects_detected == []
        assert frame.scene_type == ""
        assert frame.confidence == 0.0
        assert frame.scene_change is False
        
    def test_validation_negative_timestamp(self):
        """Test FrameAnalysis validation with negative timestamp."""
        with pytest.raises(ValueError, match="Timestamp cannot be negative"):
            FrameAnalysis(
                timestamp=-10.0,
                frame_number=300,
                description="Test frame"
            )
            
    def test_validation_negative_frame_number(self):
        """Test FrameAnalysis validation with negative frame number."""
        with pytest.raises(ValueError, match="Frame number cannot be negative"):
            FrameAnalysis(
                timestamp=10.0,
                frame_number=-300,
                description="Test frame"
            )
            
    def test_validation_invalid_confidence(self):
        """Test FrameAnalysis validation with invalid confidence."""
        with pytest.raises(ValueError, match="Confidence must be between 0.0 and 1.0"):
            FrameAnalysis(
                timestamp=10.0,
                frame_number=300,
                description="Test frame",
                confidence=1.5
            )
            
    def test_timestamp_formatted(self):
        """Test timestamp formatted property."""
        frame = FrameAnalysis(
            timestamp=125.0,  # 2:05
            frame_number=300,
            description="Test frame"
        )
        
        assert frame.timestamp_formatted == "02:05"


class TestTranscriptionSegment:
    """Test cases for TranscriptionSegment data model."""
    
    def test_init_valid(self):
        """Test TranscriptionSegment initialization with valid data."""
        segment = TranscriptionSegment(
            start=10.0,
            end=15.5,
            text="Hello world",
            language="en",
            confidence=0.95
        )
        
        assert segment.start == 10.0
        assert segment.end == 15.5
        assert segment.text == "Hello world"
        assert segment.language == "en"
        assert segment.confidence == 0.95
        
    def test_init_defaults(self):
        """Test TranscriptionSegment initialization with default values."""
        segment = TranscriptionSegment(
            start=10.0,
            end=15.0,
            text="Hello",
            language="en"
        )
        
        assert segment.confidence == 0.0
        
    def test_validation_negative_start(self):
        """Test TranscriptionSegment validation with negative start time."""
        with pytest.raises(ValueError, match="Start time cannot be negative"):
            TranscriptionSegment(
                start=-10.0,
                end=15.0,
                text="Hello",
                language="en"
            )
            
    def test_validation_negative_end(self):
        """Test TranscriptionSegment validation with negative end time."""
        with pytest.raises(ValueError, match="End time cannot be negative"):
            TranscriptionSegment(
                start=10.0,
                end=-15.0,
                text="Hello",
                language="en"
            )
            
    def test_validation_start_after_end(self):
        """Test TranscriptionSegment validation with start >= end."""
        with pytest.raises(ValueError, match="Start time must be less than end time"):
            TranscriptionSegment(
                start=15.0,
                end=10.0,
                text="Hello",
                language="en"
            )
            
    def test_validation_invalid_confidence(self):
        """Test TranscriptionSegment validation with invalid confidence."""
        with pytest.raises(ValueError, match="Confidence must be between 0.0 and 1.0"):
            TranscriptionSegment(
                start=10.0,
                end=15.0,
                text="Hello",
                language="en",
                confidence=2.0
            )
            
    def test_duration_property(self):
        """Test duration property."""
        segment = TranscriptionSegment(
            start=10.0,
            end=15.5,
            text="Hello",
            language="en"
        )
        
        assert segment.duration == 5.5
        
    def test_formatted_times(self):
        """Test formatted time properties."""
        segment = TranscriptionSegment(
            start=65.0,  # 1:05
            end=125.0,   # 2:05
            text="Hello",
            language="en"
        )
        
        assert segment.start_formatted == "01:05"
        assert segment.end_formatted == "02:05"
        assert segment.time_range_formatted == "01:05 - 02:05"


class TestAudioTranscription:
    """Test cases for AudioTranscription data model."""
    
    def test_init_valid(self):
        """Test AudioTranscription initialization with valid data."""
        segments = [
            TranscriptionSegment(0.0, 5.0, "Hello", "en"),
            TranscriptionSegment(5.0, 10.0, "world", "en")
        ]
        
        transcription = AudioTranscription(
            text="Hello world",
            language="en",
            segments=segments,
            confidence=0.9
        )
        
        assert transcription.text == "Hello world"
        assert transcription.language == "en"
        assert len(transcription.segments) == 2
        assert transcription.confidence == 0.9
        
    def test_init_defaults(self):
        """Test AudioTranscription initialization with default values."""
        transcription = AudioTranscription(
            text="Hello world",
            language="en"
        )
        
        assert transcription.segments == []
        assert transcription.confidence == 0.0
        
    def test_validation_invalid_confidence(self):
        """Test AudioTranscription validation with invalid confidence."""
        with pytest.raises(ValueError, match="Confidence must be between 0.0 and 1.0"):
            AudioTranscription(
                text="Hello",
                language="en",
                confidence=1.5
            )
            
    def test_validation_segments_order(self):
        """Test AudioTranscription validation with segments not in chronological order."""
        segments = [
            TranscriptionSegment(5.0, 10.0, "world", "en"),
            TranscriptionSegment(0.0, 5.0, "Hello", "en")  # Out of order
        ]
        
        with pytest.raises(ValueError, match="Transcription segments must be in chronological order"):
            AudioTranscription(
                text="Hello world",
                language="en",
                segments=segments
            )
            
    def test_total_duration(self):
        """Test total duration property."""
        segments = [
            TranscriptionSegment(0.0, 5.0, "Hello", "en"),
            TranscriptionSegment(5.0, 15.0, "world", "en")
        ]
        
        transcription = AudioTranscription(
            text="Hello world",
            language="en",
            segments=segments
        )
        
        assert transcription.total_duration == 15.0  # 15.0 - 0.0
        
    def test_total_duration_empty_segments(self):
        """Test total duration with empty segments."""
        transcription = AudioTranscription(
            text="Hello world",
            language="en"
        )
        
        assert transcription.total_duration == 0.0
        
    def test_segment_count(self):
        """Test segment count property."""
        segments = [
            TranscriptionSegment(0.0, 5.0, "Hello", "en"),
            TranscriptionSegment(5.0, 10.0, "world", "en")
        ]
        
        transcription = AudioTranscription(
            text="Hello world",
            language="en",
            segments=segments
        )
        
        assert transcription.segment_count == 2
        
    def test_word_count(self):
        """Test word count property."""
        transcription = AudioTranscription(
            text="Hello world this is a test",
            language="en"
        )
        
        assert transcription.word_count == 6
        
    def test_word_count_empty_text(self):
        """Test word count with empty text."""
        transcription = AudioTranscription(
            text="",
            language="en"
        )
        
        assert transcription.word_count == 0
        
    def test_get_text_at_time(self):
        """Test get text at time method."""
        segments = [
            TranscriptionSegment(0.0, 5.0, "Hello", "en"),
            TranscriptionSegment(5.0, 10.0, "world", "en"),
            TranscriptionSegment(15.0, 20.0, "test", "en")
        ]
        
        transcription = AudioTranscription(
            text="Hello world test",
            language="en",
            segments=segments
        )
        
        assert transcription.get_text_at_time(2.5) == "Hello"
        assert transcription.get_text_at_time(7.5) == "world"
        assert transcription.get_text_at_time(12.5) == ""  # Gap between segments
        assert transcription.get_text_at_time(17.5) == "test"


class TestAnalysisReport:
    """Test cases for AnalysisReport data model."""
    
    def test_init_minimal(self):
        """Test AnalysisReport initialization with minimal data."""
        video_info = VideoInfo(
            path="test.mp4", duration=120.0, fps=30.0,
            width=1920, height=1080, codec="h264",
            bitrate=5000000, file_size=75000000
        )
        
        report = AnalysisReport(video_info=video_info)
        
        assert report.video_info is video_info
        assert report.metadata == {}
        assert report.visual_analysis == []
        assert report.audio_transcription is None
        assert report.summary == ""
        assert report.key_points == []
        assert report.timeline == ""
        assert isinstance(report.generated_at, datetime)
        
    def test_has_properties(self):
        """Test has_* properties."""
        video_info = VideoInfo(
            path="test.mp4", duration=120.0, fps=30.0,
            width=1920, height=1080, codec="h264",
            bitrate=5000000, file_size=75000000
        )
        
        # Empty report
        report = AnalysisReport(video_info=video_info)
        assert not report.has_visual_analysis
        assert not report.has_audio_transcription
        assert not report.has_summary
        
        # Add visual analysis
        frame = FrameAnalysis(0.0, 0, "Test frame")
        report.visual_analysis = [frame]
        assert report.has_visual_analysis
        
        # Add audio transcription
        transcription = AudioTranscription("Hello world", "en")
        report.audio_transcription = transcription
        assert report.has_audio_transcription
        
        # Add summary
        report.summary = "This is a test video"
        assert report.has_summary
        
    def test_analysis_counts(self):
        """Test analysis count properties."""
        video_info = VideoInfo(
            path="test.mp4", duration=120.0, fps=30.0,
            width=1920, height=1080, codec="h264",
            bitrate=5000000, file_size=75000000
        )
        
        frames = [
            FrameAnalysis(0.0, 0, "Frame 1", scene_change=True),
            FrameAnalysis(30.0, 900, "Frame 2", scene_change=False),
            FrameAnalysis(60.0, 1800, "Frame 3", scene_change=True)
        ]
        
        report = AnalysisReport(
            video_info=video_info,
            visual_analysis=frames
        )
        
        assert report.total_frames_analyzed == 3
        assert report.scene_changes_count == 2
        
    def test_completeness_score(self):
        """Test analysis completeness score."""
        video_info = VideoInfo(
            path="test.mp4", duration=120.0, fps=30.0,
            width=1920, height=1080, codec="h264",
            bitrate=5000000, file_size=75000000
        )
        
        # Base score (video info only)
        report = AnalysisReport(video_info=video_info)
        assert report.analysis_completeness_score == 0.25  # 1/4
        
        # Add visual analysis
        frame = FrameAnalysis(0.0, 0, "Test frame")
        report.visual_analysis = [frame]
        assert report.analysis_completeness_score == 0.5  # 2/4
        
        # Add audio transcription
        transcription = AudioTranscription("Hello world", "en")
        report.audio_transcription = transcription
        assert report.analysis_completeness_score == 0.75  # 3/4
        
        # Add summary
        report.summary = "Complete analysis"
        assert report.analysis_completeness_score == 1.0  # 4/4
        
    def test_report_summary_stats(self):
        """Test report summary statistics."""
        video_info = VideoInfo(
            path="test.mp4", duration=120.0, fps=30.0,
            width=1920, height=1080, codec="h264",
            bitrate=5000000, file_size=10485760  # 10 MB
        )
        
        transcription = AudioTranscription("Hello world test", "en")
        frame = FrameAnalysis(0.0, 0, "Test frame")
        
        report = AnalysisReport(
            video_info=video_info,
            visual_analysis=[frame],
            audio_transcription=transcription,
            key_points=["Point 1", "Point 2"]
        )
        
        stats = report.get_report_summary_stats()
        
        assert stats['video_duration'] == 120.0
        assert stats['video_resolution'] == "1920x1080"
        assert stats['file_size_mb'] == 10.0
        assert stats['frames_analyzed'] == 1
        assert stats['scene_changes'] == 0
        assert stats['has_audio'] is True
        assert stats['audio_language'] == "en"
        assert stats['word_count'] == 3
        assert stats['key_points_count'] == 2
        assert stats['completeness_score'] == 0.75
        assert 'generated_at' in stats
        
    def test_to_text_report(self):
        """Test text report generation."""
        video_info = VideoInfo(
            path="test.mp4", duration=65.0, fps=30.0,  # 1:05
            width=1920, height=1080, codec="h264",
            bitrate=5000000, file_size=10485760
        )
        
        transcription = AudioTranscription("Hello world", "en")
        
        report = AnalysisReport(
            video_info=video_info,
            audio_transcription=transcription,
            summary="This is a test video summary",
            key_points=["Main point 1", "Main point 2"],
            timeline="[00:00] Video starts"
        )
        
        text_report = report.to_text_report()
        
        assert "VIDEO CONTENT ANALYSIS REPORT" in text_report
        assert "test.mp4" in text_report
        assert "01:05" in text_report  # Formatted duration
        assert "1920x1080" in text_report
        assert "This is a test video summary" in text_report
        assert "1. Main point 1" in text_report
        assert "2. Main point 2" in text_report
        assert "[00:00] Video starts" in text_report
        assert "Language: en" in text_report
        assert "Hello world" in text_report