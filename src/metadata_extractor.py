"""
MetadataExtractor component for extracting metadata from video files.

This module provides the MetadataExtractor class that handles extraction
of technical metadata and embedded information from video files using ffmpeg.
"""

import logging
from typing import Dict, Any, Optional
import ffmpeg

logger = logging.getLogger(__name__)


class MetadataExtractionError(Exception):
    """Exception raised when metadata extraction fails."""
    pass


class MetadataExtractor:
    """
    MetadataExtractor handles extraction of video file metadata.
    
    This class provides methods to extract technical information (codec, bitrate, etc.)
    and embedded metadata (title, description, tags) from video files using ffmpeg probe.
    """
    
    def __init__(self, video_path: str):
        """
        Initialize MetadataExtractor with video path.
        
        Args:
            video_path (str): Path to the video file
        """
        self.video_path = video_path
        self._cached_metadata: Optional[Dict[str, Any]] = None
        
    def extract_metadata(self) -> Dict[str, Any]:
        """
        Extract all available metadata from the video file.
        
        Returns:
            Dict[str, Any]: Complete metadata dictionary containing technical and embedded info
            
        Raises:
            MetadataExtractionError: If metadata extraction fails
        """
        if self._cached_metadata is not None:
            return self._cached_metadata
            
        try:
            logger.info(f"Extracting metadata from: {self.video_path}")
            
            # Get technical info and embedded info
            technical_info = self.get_technical_info()
            embedded_info = self.get_embedded_info()
            
            # Combine all metadata
            metadata = {
                'file_path': self.video_path,
                'technical': technical_info,
                'embedded': embedded_info,
                'extraction_successful': True
            }
            
            self._cached_metadata = metadata
            logger.info("Metadata extraction completed successfully")
            return metadata
            
        except Exception as e:
            error_msg = f"Failed to extract metadata from {self.video_path}: {e}"
            logger.error(error_msg)
            
            # Return partial metadata with error info
            metadata = {
                'file_path': self.video_path,
                'technical': {},
                'embedded': {},
                'extraction_successful': False,
                'error': str(e)
            }
            
            self._cached_metadata = metadata
            return metadata
            
    def get_technical_info(self) -> Dict[str, Any]:
        """
        Get technical video information using ffmpeg probe.
        
        Returns:
            Dict[str, Any]: Technical information (codec, bitrate, resolution, etc.)
            
        Raises:
            MetadataExtractionError: If technical info extraction fails
        """
        try:
            logger.debug(f"Extracting technical info from: {self.video_path}")
            
            # Use ffmpeg.probe to get detailed information
            probe_result = ffmpeg.probe(self.video_path)
            
            # Extract format information
            format_info = probe_result.get('format', {})
            
            # Find video and audio streams
            video_stream = None
            audio_stream = None
            
            for stream in probe_result.get('streams', []):
                if stream.get('codec_type') == 'video' and video_stream is None:
                    video_stream = stream
                elif stream.get('codec_type') == 'audio' and audio_stream is None:
                    audio_stream = stream
                    
            # Extract technical information
            technical_info = {
                # File information
                'filename': format_info.get('filename', ''),
                'format_name': format_info.get('format_name', ''),
                'format_long_name': format_info.get('format_long_name', ''),
                'duration': float(format_info.get('duration', 0)),
                'size': int(format_info.get('size', 0)),
                'bit_rate': int(format_info.get('bit_rate', 0)) if format_info.get('bit_rate') else 0,
                'probe_score': format_info.get('probe_score', 0),
                
                # Video stream information
                'video': {},
                'audio': {},
                
                # Stream counts
                'nb_streams': format_info.get('nb_streams', 0),
                'nb_programs': format_info.get('nb_programs', 0)
            }
            
            # Video stream details
            if video_stream:
                technical_info['video'] = {
                    'codec_name': video_stream.get('codec_name', ''),
                    'codec_long_name': video_stream.get('codec_long_name', ''),
                    'profile': video_stream.get('profile', ''),
                    'width': int(video_stream.get('width', 0)),
                    'height': int(video_stream.get('height', 0)),
                    'coded_width': int(video_stream.get('coded_width', 0)),
                    'coded_height': int(video_stream.get('coded_height', 0)),
                    'has_b_frames': video_stream.get('has_b_frames', 0),
                    'sample_aspect_ratio': video_stream.get('sample_aspect_ratio', ''),
                    'display_aspect_ratio': video_stream.get('display_aspect_ratio', ''),
                    'pix_fmt': video_stream.get('pix_fmt', ''),
                    'level': video_stream.get('level', 0),
                    'color_range': video_stream.get('color_range', ''),
                    'color_space': video_stream.get('color_space', ''),
                    'color_transfer': video_stream.get('color_transfer', ''),
                    'color_primaries': video_stream.get('color_primaries', ''),
                    'r_frame_rate': video_stream.get('r_frame_rate', ''),
                    'avg_frame_rate': video_stream.get('avg_frame_rate', ''),
                    'time_base': video_stream.get('time_base', ''),
                    'start_pts': video_stream.get('start_pts', 0),
                    'start_time': float(video_stream.get('start_time', 0)),
                    'duration_ts': video_stream.get('duration_ts', 0),
                    'duration': float(video_stream.get('duration', 0)),
                    'bit_rate': int(video_stream.get('bit_rate', 0)) if video_stream.get('bit_rate') else 0,
                    'nb_frames': int(video_stream.get('nb_frames', 0)) if video_stream.get('nb_frames') else 0
                }
                
            # Audio stream details
            if audio_stream:
                technical_info['audio'] = {
                    'codec_name': audio_stream.get('codec_name', ''),
                    'codec_long_name': audio_stream.get('codec_long_name', ''),
                    'profile': audio_stream.get('profile', ''),
                    'sample_fmt': audio_stream.get('sample_fmt', ''),
                    'sample_rate': int(audio_stream.get('sample_rate', 0)),
                    'channels': int(audio_stream.get('channels', 0)),
                    'channel_layout': audio_stream.get('channel_layout', ''),
                    'bits_per_sample': int(audio_stream.get('bits_per_sample', 0)),
                    'r_frame_rate': audio_stream.get('r_frame_rate', ''),
                    'avg_frame_rate': audio_stream.get('avg_frame_rate', ''),
                    'time_base': audio_stream.get('time_base', ''),
                    'start_pts': audio_stream.get('start_pts', 0),
                    'start_time': float(audio_stream.get('start_time', 0)),
                    'duration_ts': audio_stream.get('duration_ts', 0),
                    'duration': float(audio_stream.get('duration', 0)),
                    'bit_rate': int(audio_stream.get('bit_rate', 0)) if audio_stream.get('bit_rate') else 0,
                    'nb_frames': int(audio_stream.get('nb_frames', 0)) if audio_stream.get('nb_frames') else 0
                }
                
            logger.debug("Technical info extraction completed")
            return technical_info
            
        except ffmpeg.Error as e:
            error_msg = f"FFmpeg error while extracting technical info: {e}"
            logger.error(error_msg)
            raise MetadataExtractionError(error_msg)
        except Exception as e:
            error_msg = f"Unexpected error while extracting technical info: {e}"
            logger.error(error_msg)
            raise MetadataExtractionError(error_msg)
            
    def get_embedded_info(self) -> Dict[str, Any]:
        """
        Get embedded metadata information (title, description, tags, etc.).
        
        Returns:
            Dict[str, Any]: Embedded metadata information
            
        Raises:
            MetadataExtractionError: If embedded info extraction fails
        """
        try:
            logger.debug(f"Extracting embedded info from: {self.video_path}")
            
            # Use ffmpeg.probe to get metadata
            probe_result = ffmpeg.probe(self.video_path)
            
            # Extract format-level tags
            format_tags = probe_result.get('format', {}).get('tags', {})
            
            # Extract stream-level tags (combine from all streams)
            stream_tags = {}
            for stream in probe_result.get('streams', []):
                stream_stream_tags = stream.get('tags', {})
                stream_tags.update(stream_stream_tags)
                
            # Combine all tags
            all_tags = {}
            all_tags.update(format_tags)
            all_tags.update(stream_tags)
            
            # Normalize tag keys (convert to lowercase for consistency)
            normalized_tags = {}
            for key, value in all_tags.items():
                normalized_key = key.lower().replace('-', '_').replace(' ', '_')
                normalized_tags[normalized_key] = value
                
            # Extract common embedded information
            embedded_info = {
                # Basic metadata
                'title': normalized_tags.get('title', ''),
                'description': normalized_tags.get('description', normalized_tags.get('comment', '')),
                'artist': normalized_tags.get('artist', normalized_tags.get('author', '')),
                'album': normalized_tags.get('album', ''),
                'date': normalized_tags.get('date', normalized_tags.get('creation_time', '')),
                'genre': normalized_tags.get('genre', ''),
                'copyright': normalized_tags.get('copyright', ''),
                
                # Technical metadata
                'encoder': normalized_tags.get('encoder', ''),
                'software': normalized_tags.get('software', ''),
                'handler_name': normalized_tags.get('handler_name', ''),
                
                # Custom metadata
                'keywords': normalized_tags.get('keywords', normalized_tags.get('tags', '')),
                'subject': normalized_tags.get('subject', ''),
                'category': normalized_tags.get('category', ''),
                'language': normalized_tags.get('language', ''),
                
                # Raw tags for reference
                'raw_tags': all_tags,
                'has_embedded_metadata': len(all_tags) > 0
            }
            
            logger.debug(f"Embedded info extraction completed. Found {len(all_tags)} tags")
            return embedded_info
            
        except ffmpeg.Error as e:
            error_msg = f"FFmpeg error while extracting embedded info: {e}"
            logger.error(error_msg)
            # Don't raise exception for embedded info - it's optional
            logger.warning("Continuing without embedded metadata")
            return {
                'title': '',
                'description': '',
                'artist': '',
                'album': '',
                'date': '',
                'genre': '',
                'copyright': '',
                'encoder': '',
                'software': '',
                'handler_name': '',
                'keywords': '',
                'subject': '',
                'category': '',
                'language': '',
                'raw_tags': {},
                'has_embedded_metadata': False,
                'extraction_error': str(e)
            }
        except Exception as e:
            error_msg = f"Unexpected error while extracting embedded info: {e}"
            logger.error(error_msg)
            # Don't raise exception for embedded info - it's optional
            logger.warning("Continuing without embedded metadata")
            return {
                'title': '',
                'description': '',
                'artist': '',
                'album': '',
                'date': '',
                'genre': '',
                'copyright': '',
                'encoder': '',
                'software': '',
                'handler_name': '',
                'keywords': '',
                'subject': '',
                'category': '',
                'language': '',
                'raw_tags': {},
                'has_embedded_metadata': False,
                'extraction_error': str(e)
            }