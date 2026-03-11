"""
Data models for the Video Content Analyzer.

This module contains dataclass definitions for all the data structures
used throughout the video analysis system.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from datetime import datetime


@dataclass
class VideoInfo:
    """
    Data model for video file information and metadata.
    
    Contains basic video properties extracted from the file including
    technical specifications and file system information.
    """
    path: str
    duration: float  # seconds
    fps: float
    width: int
    height: int
    codec: str
    bitrate: int
    file_size: int  # bytes
    
    def __post_init__(self):
        """Validate video info after initialization."""
        if self.duration < 0:
            raise ValueError("Duration cannot be negative")
        if self.fps < 0:
            raise ValueError("FPS cannot be negative")
        if self.width < 0 or self.height < 0:
            raise ValueError("Width and height cannot be negative")
        if self.file_size < 0:
            raise ValueError("File size cannot be negative")
            
    @property
    def resolution_string(self) -> str:
        """Get resolution as a formatted string (e.g., '1920x1080')."""
        return f"{self.width}x{self.height}"
        
    @property
    def duration_formatted(self) -> str:
        """Get duration as formatted string (MM:SS)."""
        minutes = int(self.duration // 60)
        seconds = int(self.duration % 60)
        return f"{minutes:02d}:{seconds:02d}"
        
    @property
    def file_size_mb(self) -> float:
        """Get file size in megabytes."""
        return self.file_size / (1024 * 1024)


@dataclass
class FrameAnalysis:
    """
    Data model for individual frame analysis results.
    
    Contains the analysis results for a single video frame including
    timestamp, description, detected objects, and scene information.
    """
    timestamp: float  # seconds
    frame_number: int
    description: str
    objects_detected: List[str] = field(default_factory=list)
    scene_type: str = ""
    confidence: float = 0.0
    scene_change: bool = False
    
    def __post_init__(self):
        """Validate frame analysis after initialization."""
        if self.timestamp < 0:
            raise ValueError("Timestamp cannot be negative")
        if self.frame_number < 0:
            raise ValueError("Frame number cannot be negative")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("Confidence must be between 0.0 and 1.0")
            
    @property
    def timestamp_formatted(self) -> str:
        """Get timestamp as formatted string (MM:SS)."""
        minutes = int(self.timestamp // 60)
        seconds = int(self.timestamp % 60)
        return f"{minutes:02d}:{seconds:02d}"


@dataclass
class TranscriptionSegment:
    """
    Data model for a segment of transcribed audio.
    
    Represents a continuous segment of speech with start/end times,
    transcribed text, and language information.
    """
    start: float  # seconds
    end: float    # seconds
    text: str
    language: str
    confidence: float = 0.0
    
    def __post_init__(self):
        """Validate transcription segment after initialization."""
        if self.start < 0:
            raise ValueError("Start time cannot be negative")
        if self.end < 0:
            raise ValueError("End time cannot be negative")
        if self.start >= self.end:
            raise ValueError("Start time must be less than end time")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("Confidence must be between 0.0 and 1.0")
            
    @property
    def duration(self) -> float:
        """Get segment duration in seconds."""
        return self.end - self.start
        
    @property
    def start_formatted(self) -> str:
        """Get start time as formatted string (MM:SS)."""
        minutes = int(self.start // 60)
        seconds = int(self.start % 60)
        return f"{minutes:02d}:{seconds:02d}"
        
    @property
    def end_formatted(self) -> str:
        """Get end time as formatted string (MM:SS)."""
        minutes = int(self.end // 60)
        seconds = int(self.end % 60)
        return f"{minutes:02d}:{seconds:02d}"
        
    @property
    def time_range_formatted(self) -> str:
        """Get time range as formatted string (MM:SS - MM:SS)."""
        return f"{self.start_formatted} - {self.end_formatted}"


@dataclass
class AudioTranscription:
    """
    Data model for complete audio transcription results.
    
    Contains the full transcription text, detected language,
    and list of individual transcription segments.
    """
    text: str
    language: str
    segments: List[TranscriptionSegment] = field(default_factory=list)
    confidence: float = 0.0
    
    def __post_init__(self):
        """Validate audio transcription after initialization."""
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("Confidence must be between 0.0 and 1.0")
        
        # Validate that segments are in chronological order
        for i in range(1, len(self.segments)):
            if self.segments[i].start < self.segments[i-1].start:
                raise ValueError("Transcription segments must be in chronological order")
                
    @property
    def total_duration(self) -> float:
        """Get total duration covered by all segments."""
        if not self.segments:
            return 0.0
        return self.segments[-1].end - self.segments[0].start
        
    @property
    def segment_count(self) -> int:
        """Get number of transcription segments."""
        return len(self.segments)
        
    @property
    def word_count(self) -> int:
        """Get approximate word count of transcribed text."""
        return len(self.text.split()) if self.text else 0
        
    def get_text_at_time(self, timestamp: float) -> str:
        """
        Get transcribed text at a specific timestamp.
        
        Args:
            timestamp (float): Time in seconds
            
        Returns:
            str: Text being spoken at the given timestamp, or empty string if none
        """
        for segment in self.segments:
            if segment.start <= timestamp <= segment.end:
                return segment.text
        return ""


@dataclass
class AnalysisReport:
    """
    Data model for the complete video analysis report.
    
    Contains all analysis results including video info, metadata,
    visual analysis, audio transcription, and generated summary.
    """
    video_info: VideoInfo
    metadata: Dict[str, Any] = field(default_factory=dict)
    visual_analysis: List[FrameAnalysis] = field(default_factory=list)
    audio_transcription: Optional[AudioTranscription] = None
    summary: str = ""
    key_points: List[str] = field(default_factory=list)
    timeline: str = ""
    generated_at: datetime = field(default_factory=datetime.now)
    
    @property
    def has_visual_analysis(self) -> bool:
        """Check if visual analysis is available."""
        return len(self.visual_analysis) > 0
        
    @property
    def has_audio_transcription(self) -> bool:
        """Check if audio transcription is available."""
        return self.audio_transcription is not None and bool(self.audio_transcription.text)
        
    @property
    def has_summary(self) -> bool:
        """Check if summary is available."""
        return bool(self.summary.strip())
        
    @property
    def total_frames_analyzed(self) -> int:
        """Get total number of frames analyzed."""
        return len(self.visual_analysis)
        
    @property
    def scene_changes_count(self) -> int:
        """Get number of detected scene changes."""
        return sum(1 for frame in self.visual_analysis if frame.scene_change)
        
    @property
    def analysis_completeness_score(self) -> float:
        """
        Get completeness score (0.0 to 1.0) based on available analysis components.
        
        Returns:
            float: Score from 0.0 (no analysis) to 1.0 (complete analysis)
        """
        score = 0.0
        max_score = 4.0
        
        # Video info is always required (base score)
        score += 1.0
        
        # Visual analysis
        if self.has_visual_analysis:
            score += 1.0
            
        # Audio transcription
        if self.has_audio_transcription:
            score += 1.0
            
        # Summary
        if self.has_summary:
            score += 1.0
            
        return score / max_score
        
    def get_report_summary_stats(self) -> Dict[str, Any]:
        """
        Get summary statistics about the analysis report.
        
        Returns:
            Dict[str, Any]: Dictionary containing various statistics
        """
        stats = {
            'video_duration': self.video_info.duration,
            'video_resolution': self.video_info.resolution_string,
            'file_size_mb': self.video_info.file_size_mb,
            'frames_analyzed': self.total_frames_analyzed,
            'scene_changes': self.scene_changes_count,
            'has_audio': self.has_audio_transcription,
            'audio_language': self.audio_transcription.language if self.audio_transcription else None,
            'word_count': self.audio_transcription.word_count if self.audio_transcription else 0,
            'key_points_count': len(self.key_points),
            'completeness_score': self.analysis_completeness_score,
            'generated_at': self.generated_at.isoformat()
        }
        
        return stats
        
    def to_text_report(self) -> str:
        """
        Generate a formatted text report.
        
        Returns:
            str: Formatted text report suitable for saving to file
        """
        lines = []
        
        # Header
        lines.append("=" * 60)
        lines.append("VIDEO CONTENT ANALYSIS REPORT")
        lines.append("=" * 60)
        lines.append(f"Generated: {self.generated_at.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")
        
        # Video Information
        lines.append("VIDEO INFORMATION")
        lines.append("-" * 20)
        lines.append(f"File: {self.video_info.path}")
        lines.append(f"Duration: {self.video_info.duration_formatted}")
        lines.append(f"Resolution: {self.video_info.resolution_string}")
        lines.append(f"FPS: {self.video_info.fps}")
        lines.append(f"Codec: {self.video_info.codec}")
        lines.append(f"File Size: {self.video_info.file_size_mb:.1f} MB")
        lines.append("")
        
        # Summary
        if self.has_summary:
            lines.append("SUMMARY")
            lines.append("-" * 10)
            lines.append(self.summary)
            lines.append("")
            
        # Key Points
        if self.key_points:
            lines.append("KEY POINTS")
            lines.append("-" * 12)
            for i, point in enumerate(self.key_points, 1):
                lines.append(f"{i}. {point}")
            lines.append("")
            
        # Timeline
        if self.timeline:
            lines.append("TIMELINE")
            lines.append("-" * 10)
            lines.append(self.timeline)
            lines.append("")
            
        # Audio Transcription
        if self.has_audio_transcription:
            lines.append("AUDIO TRANSCRIPTION")
            lines.append("-" * 20)
            lines.append(f"Language: {self.audio_transcription.language}")
            lines.append(f"Word Count: {self.audio_transcription.word_count}")
            lines.append("")
            lines.append("Full Transcription:")
            lines.append(self.audio_transcription.text)
            lines.append("")
            
        # Visual Analysis Summary
        if self.has_visual_analysis:
            lines.append("VISUAL ANALYSIS SUMMARY")
            lines.append("-" * 25)
            lines.append(f"Frames Analyzed: {self.total_frames_analyzed}")
            lines.append(f"Scene Changes: {self.scene_changes_count}")
            lines.append("")
            
            # Sample frame descriptions
            lines.append("Sample Frame Descriptions:")
            for frame in self.visual_analysis[:5]:  # Show first 5 frames
                lines.append(f"[{frame.timestamp_formatted}] {frame.description}")
            if len(self.visual_analysis) > 5:
                lines.append(f"... and {len(self.visual_analysis) - 5} more frames")
            lines.append("")
            
        # Footer
        lines.append("=" * 60)
        lines.append("End of Report")
        lines.append("=" * 60)
        
        return "\n".join(lines)