"""
Tests for MetadataExtractor component.

This module contains unit tests for the MetadataExtractor class to verify
metadata extraction functionality for video files.
"""

import pytest
from unittest.mock import patch, MagicMock
from src.metadata_extractor import MetadataExtractor, MetadataExtractionError


class TestMetadataExtractor:
    """Test cases for MetadataExtractor class."""
    
    def test_init(self):
        """Test MetadataExtractor initialization."""
        extractor = MetadataExtractor("test_video.mp4")
        
        assert extractor.video_path == "test_video.mp4"
        assert extractor._cached_metadata is None
        
    @patch('src.metadata_extractor.ffmpeg.probe')
    def test_extract_metadata_success(self, mock_probe):
        """Test successful metadata extraction."""
        # Mock ffmpeg probe response
        mock_probe.return_value = {
            'format': {
                'filename': 'test_video.mp4',
                'format_name': 'mov,mp4,m4a,3gp,3g2,mj2',
                'format_long_name': 'QuickTime / MOV',
                'duration': '120.5',
                'size': '75000000',
                'bit_rate': '5000000',
                'probe_score': 100,
                'nb_streams': 2,
                'nb_programs': 0,
                'tags': {
                    'title': 'Test Video',
                    'description': 'A test video file',
                    'artist': 'Test Artist'
                }
            },
            'streams': [
                {
                    'codec_type': 'video',
                    'codec_name': 'h264',
                    'codec_long_name': 'H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10',
                    'width': 1920,
                    'height': 1080,
                    'r_frame_rate': '30/1',
                    'avg_frame_rate': '30/1',
                    'time_base': '1/30000',
                    'start_time': '0.000000',
                    'duration': '120.500000',
                    'bit_rate': '4000000',
                    'nb_frames': '3615'
                },
                {
                    'codec_type': 'audio',
                    'codec_name': 'aac',
                    'codec_long_name': 'AAC (Advanced Audio Coding)',
                    'sample_rate': '44100',
                    'channels': 2,
                    'channel_layout': 'stereo',
                    'time_base': '1/44100',
                    'start_time': '0.000000',
                    'duration': '120.500000',
                    'bit_rate': '128000'
                }
            ]
        }
        
        extractor = MetadataExtractor("test_video.mp4")
        metadata = extractor.extract_metadata()
        
        assert metadata['file_path'] == "test_video.mp4"
        assert metadata['extraction_successful'] is True
        assert 'technical' in metadata
        assert 'embedded' in metadata
        
        # Check technical info
        technical = metadata['technical']
        assert technical['filename'] == 'test_video.mp4'
        assert technical['duration'] == 120.5
        assert technical['size'] == 75000000
        assert technical['bit_rate'] == 5000000
        
        # Check video stream info
        video_info = technical['video']
        assert video_info['codec_name'] == 'h264'
        assert video_info['width'] == 1920
        assert video_info['height'] == 1080
        assert video_info['bit_rate'] == 4000000
        
        # Check audio stream info
        audio_info = technical['audio']
        assert audio_info['codec_name'] == 'aac'
        assert audio_info['sample_rate'] == 44100
        assert audio_info['channels'] == 2
        
        # Check embedded info
        embedded = metadata['embedded']
        assert embedded['title'] == 'Test Video'
        assert embedded['description'] == 'A test video file'
        assert embedded['artist'] == 'Test Artist'
        assert embedded['has_embedded_metadata'] is True
        
        # Test caching
        metadata2 = extractor.extract_metadata()
        assert metadata is metadata2  # Should return cached result
        
    @patch('src.metadata_extractor.ffmpeg.probe')
    def test_extract_metadata_failure(self, mock_probe):
        """Test metadata extraction failure."""
        mock_probe.side_effect = Exception("FFmpeg probe failed")
        
        extractor = MetadataExtractor("test_video.mp4")
        metadata = extractor.extract_metadata()
        
        assert metadata['file_path'] == "test_video.mp4"
        assert metadata['extraction_successful'] is False
        assert 'error' in metadata
        assert metadata['technical'] == {}
        assert metadata['embedded'] == {}
        
    @patch('src.metadata_extractor.ffmpeg.probe')
    def test_get_technical_info_success(self, mock_probe):
        """Test successful technical info extraction."""
        mock_probe.return_value = {
            'format': {
                'filename': 'test.mp4',
                'format_name': 'mov,mp4',
                'duration': '60.0',
                'size': '50000000',
                'bit_rate': '3000000'
            },
            'streams': [
                {
                    'codec_type': 'video',
                    'codec_name': 'h264',
                    'width': 1280,
                    'height': 720,
                    'r_frame_rate': '25/1',
                    'duration': '60.0',
                    'bit_rate': '2500000'
                }
            ]
        }
        
        extractor = MetadataExtractor("test.mp4")
        technical_info = extractor.get_technical_info()
        
        assert technical_info['filename'] == 'test.mp4'
        assert technical_info['format_name'] == 'mov,mp4'
        assert technical_info['duration'] == 60.0
        assert technical_info['size'] == 50000000
        assert technical_info['bit_rate'] == 3000000
        
        # Check video stream
        video_info = technical_info['video']
        assert video_info['codec_name'] == 'h264'
        assert video_info['width'] == 1280
        assert video_info['height'] == 720
        assert video_info['bit_rate'] == 2500000
        
        # Check audio stream (should be empty)
        assert technical_info['audio'] == {}
        
    @patch('src.metadata_extractor.ffmpeg.probe')
    def test_get_technical_info_no_video_stream(self, mock_probe):
        """Test technical info extraction with no video stream."""
        mock_probe.return_value = {
            'format': {
                'filename': 'audio_only.mp3',
                'format_name': 'mp3',
                'duration': '180.0'
            },
            'streams': [
                {
                    'codec_type': 'audio',
                    'codec_name': 'mp3',
                    'sample_rate': '44100',
                    'channels': 2
                }
            ]
        }
        
        extractor = MetadataExtractor("audio_only.mp3")
        technical_info = extractor.get_technical_info()
        
        assert technical_info['filename'] == 'audio_only.mp3'
        assert technical_info['video'] == {}  # No video stream
        
        # Check audio stream
        audio_info = technical_info['audio']
        assert audio_info['codec_name'] == 'mp3'
        assert audio_info['sample_rate'] == 44100
        assert audio_info['channels'] == 2
        
    @patch('src.metadata_extractor.ffmpeg.probe')
    def test_get_technical_info_ffmpeg_error(self, mock_probe):
        """Test technical info extraction with ffmpeg error."""
        mock_probe.side_effect = Exception("FFmpeg probe error")
        
        extractor = MetadataExtractor("invalid.mp4")
        
        with pytest.raises(MetadataExtractionError, match="Unexpected error while extracting technical info"):
            extractor.get_technical_info()
            
    @patch('src.metadata_extractor.ffmpeg.probe')
    def test_get_embedded_info_success(self, mock_probe):
        """Test successful embedded info extraction."""
        mock_probe.return_value = {
            'format': {
                'tags': {
                    'title': 'My Video Title',
                    'description': 'Video description',
                    'artist': 'Video Creator',
                    'date': '2023-01-01',
                    'genre': 'Educational',
                    'copyright': '© 2023 Creator'
                }
            },
            'streams': [
                {
                    'codec_type': 'video',
                    'tags': {
                        'encoder': 'H.264 Encoder',
                        'handler_name': 'VideoHandler'
                    }
                },
                {
                    'codec_type': 'audio',
                    'tags': {
                        'language': 'eng'
                    }
                }
            ]
        }
        
        extractor = MetadataExtractor("test.mp4")
        embedded_info = extractor.get_embedded_info()
        
        assert embedded_info['title'] == 'My Video Title'
        assert embedded_info['description'] == 'Video description'
        assert embedded_info['artist'] == 'Video Creator'
        assert embedded_info['date'] == '2023-01-01'
        assert embedded_info['genre'] == 'Educational'
        assert embedded_info['copyright'] == '© 2023 Creator'
        assert embedded_info['encoder'] == 'H.264 Encoder'
        assert embedded_info['handler_name'] == 'VideoHandler'
        assert embedded_info['language'] == 'eng'
        assert embedded_info['has_embedded_metadata'] is True
        
        # Check raw tags
        raw_tags = embedded_info['raw_tags']
        assert 'title' in raw_tags
        assert 'encoder' in raw_tags
        assert 'language' in raw_tags
        
    @patch('src.metadata_extractor.ffmpeg.probe')
    def test_get_embedded_info_no_tags(self, mock_probe):
        """Test embedded info extraction with no tags."""
        mock_probe.return_value = {
            'format': {},
            'streams': [
                {
                    'codec_type': 'video'
                }
            ]
        }
        
        extractor = MetadataExtractor("test.mp4")
        embedded_info = extractor.get_embedded_info()
        
        assert embedded_info['title'] == ''
        assert embedded_info['description'] == ''
        assert embedded_info['artist'] == ''
        assert embedded_info['has_embedded_metadata'] is False
        assert embedded_info['raw_tags'] == {}
        
    @patch('src.metadata_extractor.ffmpeg.probe')
    def test_get_embedded_info_with_alternative_tags(self, mock_probe):
        """Test embedded info extraction with alternative tag names."""
        mock_probe.return_value = {
            'format': {
                'tags': {
                    'comment': 'This is a comment instead of description',
                    'author': 'Author Name',
                    'creation_time': '2023-06-15T10:30:00.000000Z',
                    'tags': 'video,tutorial,education'
                }
            },
            'streams': []
        }
        
        extractor = MetadataExtractor("test.mp4")
        embedded_info = extractor.get_embedded_info()
        
        # Should use alternative tag names
        assert embedded_info['description'] == 'This is a comment instead of description'
        assert embedded_info['artist'] == 'Author Name'
        assert embedded_info['date'] == '2023-06-15T10:30:00.000000Z'
        assert embedded_info['keywords'] == 'video,tutorial,education'
        
    @patch('src.metadata_extractor.ffmpeg.probe')
    def test_get_embedded_info_ffmpeg_error(self, mock_probe):
        """Test embedded info extraction with ffmpeg error."""
        mock_probe.side_effect = Exception("FFmpeg probe error")
        
        extractor = MetadataExtractor("invalid.mp4")
        embedded_info = extractor.get_embedded_info()
        
        # Should return empty info instead of raising exception
        assert embedded_info['title'] == ''
        assert embedded_info['description'] == ''
        assert embedded_info['has_embedded_metadata'] is False
        assert 'extraction_error' in embedded_info
        
    @patch('src.metadata_extractor.ffmpeg.probe')
    def test_tag_normalization(self, mock_probe):
        """Test tag key normalization."""
        mock_probe.return_value = {
            'format': {
                'tags': {
                    'Title': 'Test Title',  # Capital T
                    'DESCRIPTION': 'Test Description',  # All caps
                    'creation-time': '2023-01-01',  # Hyphen
                    'Handler Name': 'Test Handler'  # Space
                }
            },
            'streams': []
        }
        
        extractor = MetadataExtractor("test.mp4")
        embedded_info = extractor.get_embedded_info()
        
        # Check that tags were normalized and mapped correctly
        assert embedded_info['title'] == 'Test Title'
        assert embedded_info['description'] == 'Test Description'
        assert embedded_info['date'] == '2023-01-01'
        assert embedded_info['handler_name'] == 'Test Handler'