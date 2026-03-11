"""
Tests for main CLI module.

This module contains unit tests for the command-line interface
to verify argument parsing, validation, and execution flow.
"""

import pytest
import sys
import os
import tempfile
from unittest.mock import patch, MagicMock, mock_open
from argparse import Namespace

# Add main module to path for testing
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import main


class TestArgumentParsing:
    """Test cases for command line argument parsing."""
    
    def test_create_parser(self):
        """Test parser creation."""
        parser = main.create_parser()
        
        assert parser.prog == 'video-analyzer'
        assert '--video' in parser._option_string_actions
        assert '--output' in parser._option_string_actions
        assert '--detailed' in parser._option_string_actions
        
    def test_parse_required_args(self):
        """Test parsing with required arguments only."""
        parser = main.create_parser()
        args = parser.parse_args(['--video', 'test.mp4'])
        
        assert args.video == 'test.mp4'
        assert args.output is None
        assert args.detailed is False
        assert args.config is None
        assert args.language is None
        assert args.verbose is False
        assert args.quiet is False
        
    def test_parse_all_args(self):
        """Test parsing with all arguments."""
        parser = main.create_parser()
        args = parser.parse_args([
            '--video', 'test.mp4',
            '--output', 'report.txt',
            '--detailed',
            '--config', 'config.yaml',
            '--language', 'ru',
            '--verbose'
        ])
        
        assert args.video == 'test.mp4'
        assert args.output == 'report.txt'
        assert args.detailed is True
        assert args.config == 'config.yaml'
        assert args.language == 'ru'
        assert args.verbose is True
        assert args.quiet is False
        
    def test_parse_short_args(self):
        """Test parsing with short argument forms."""
        parser = main.create_parser()
        args = parser.parse_args(['-v', 'test.mp4', '-o', 'report.txt', '-d', '-V'])
        
        assert args.video == 'test.mp4'
        assert args.output == 'report.txt'
        assert args.detailed is True
        assert args.verbose is True
        
    def test_parse_missing_required_arg(self):
        """Test parsing fails when required argument is missing."""
        parser = main.create_parser()
        
        with pytest.raises(SystemExit):
            parser.parse_args(['--output', 'report.txt'])


class TestArgumentValidation:
    """Test cases for argument validation."""
    
    @patch('os.path.exists')
    @patch('os.access')
    def test_validate_valid_args(self, mock_access, mock_exists):
        """Test validation with valid arguments."""
        mock_exists.return_value = True
        mock_access.return_value = True
        
        args = Namespace(
            video='test.mp4',
            output=None,
            config=None,
            verbose=False,
            quiet=False
        )
        
        # Should not raise any exception
        main.validate_arguments(args)
        
    @patch('os.path.exists')
    def test_validate_nonexistent_video(self, mock_exists):
        """Test validation with non-existent video file."""
        mock_exists.return_value = False
        
        args = Namespace(
            video='nonexistent.mp4',
            output=None,
            config=None,
            verbose=False,
            quiet=False
        )
        
        with pytest.raises(SystemExit):
            main.validate_arguments(args)
            
    @patch('os.path.exists')
    @patch('os.access')
    def test_validate_unreadable_video(self, mock_access, mock_exists):
        """Test validation with unreadable video file."""
        mock_exists.return_value = True
        mock_access.return_value = False
        
        args = Namespace(
            video='unreadable.mp4',
            output=None,
            config=None,
            verbose=False,
            quiet=False
        )
        
        with pytest.raises(SystemExit):
            main.validate_arguments(args)
            
    @patch('os.path.exists')
    @patch('os.access')
    def test_validate_nonexistent_config(self, mock_access, mock_exists):
        """Test validation with non-existent config file."""
        def exists_side_effect(path):
            return path == 'test.mp4'  # Video exists, config doesn't
            
        mock_exists.side_effect = exists_side_effect
        mock_access.return_value = True
        
        args = Namespace(
            video='test.mp4',
            output=None,
            config='nonexistent.yaml',
            verbose=False,
            quiet=False
        )
        
        with pytest.raises(SystemExit):
            main.validate_arguments(args)
            
    @patch('os.path.exists')
    @patch('os.access')
    def test_validate_conflicting_verbosity(self, mock_access, mock_exists):
        """Test validation with conflicting verbosity options."""
        mock_exists.return_value = True
        mock_access.return_value = True
        
        args = Namespace(
            video='test.mp4',
            output=None,
            config=None,
            verbose=True,
            quiet=True
        )
        
        with pytest.raises(SystemExit):
            main.validate_arguments(args)
            
    @patch('os.path.exists')
    @patch('os.access')
    @patch('os.makedirs')
    def test_validate_create_output_directory(self, mock_makedirs, mock_access, mock_exists):
        """Test validation creates output directory if needed."""
        def exists_side_effect(path):
            if path == 'test.mp4':
                return True
            elif path.endswith('output'):
                return False  # Output directory doesn't exist
            return True
            
        mock_exists.side_effect = exists_side_effect
        mock_access.return_value = True
        
        args = Namespace(
            video='test.mp4',
            output='output/report.txt',
            config=None,
            verbose=False,
            quiet=False
        )
        
        main.validate_arguments(args)
        mock_makedirs.assert_called_once()


class TestConfigurationLoading:
    """Test cases for configuration loading."""
    
    @patch('builtins.open', new_callable=mock_open, read_data='visual:\n  model: test_model')
    @patch('yaml.safe_load')
    def test_load_custom_config_success(self, mock_yaml, mock_file):
        """Test successful custom configuration loading."""
        mock_yaml.return_value = {'visual': {'model': 'test_model'}}
        
        config = main.load_custom_config('config.yaml')
        
        assert config == {'visual': {'model': 'test_model'}}
        mock_file.assert_called_once_with('config.yaml', 'r', encoding='utf-8')
        
    @patch('builtins.open', new_callable=mock_open)
    @patch('yaml.safe_load')
    def test_load_custom_config_empty(self, mock_yaml, mock_file):
        """Test loading empty configuration file."""
        mock_yaml.return_value = None
        
        config = main.load_custom_config('config.yaml')
        
        assert config == {}
        
    @patch('builtins.open', side_effect=FileNotFoundError())
    def test_load_custom_config_file_not_found(self, mock_file):
        """Test loading non-existent configuration file."""
        with pytest.raises(SystemExit):
            main.load_custom_config('nonexistent.yaml')
            
    @patch('sys.modules', {'yaml': None})  # Simulate missing PyYAML
    def test_load_custom_config_no_yaml(self):
        """Test loading configuration without PyYAML installed."""
        with pytest.raises(SystemExit):
            main.load_custom_config('config.yaml')


class TestLoggingSetup:
    """Test cases for logging setup."""
    
    @patch('main.setup_logging')
    def test_setup_logging_quiet(self, mock_setup):
        """Test logging setup with quiet mode."""
        args = Namespace(quiet=True, verbose=False)
        
        main.setup_logging_from_args(args)
        
        mock_setup.assert_called_once()
        # Check that ERROR level was passed
        call_args = mock_setup.call_args
        assert call_args[1]['level'] == 40  # logging.ERROR
        
    @patch('main.setup_logging')
    def test_setup_logging_verbose(self, mock_setup):
        """Test logging setup with verbose mode."""
        args = Namespace(quiet=False, verbose=True)
        
        main.setup_logging_from_args(args)
        
        mock_setup.assert_called_once()
        # Check that DEBUG level was passed
        call_args = mock_setup.call_args
        assert call_args[1]['level'] == 10  # logging.DEBUG
        
    @patch('main.setup_logging')
    def test_setup_logging_normal(self, mock_setup):
        """Test logging setup with normal mode."""
        args = Namespace(quiet=False, verbose=False)
        
        main.setup_logging_from_args(args)
        
        mock_setup.assert_called_once()
        # Check that INFO level was passed
        call_args = mock_setup.call_args
        assert call_args[1]['level'] == 20  # logging.INFO


class TestOutputFunctions:
    """Test cases for output functions."""
    
    @patch('builtins.print')
    def test_print_analysis_info_normal(self, mock_print):
        """Test printing analysis info in normal mode."""
        args = Namespace(
            video='test.mp4',
            output='report.txt',
            detailed=True,
            language='ru',
            quiet=False
        )
        
        mock_analyzer = MagicMock()
        mock_analyzer.get_analysis_stats.return_value = {
            'visual_model': 'test_visual_model',
            'audio_model': 'test_audio_model',
            'summarization_available': True
        }
        
        main.print_analysis_info(args, mock_analyzer)
        
        # Should have printed multiple lines
        assert mock_print.call_count > 5
        
    @patch('builtins.print')
    def test_print_analysis_info_quiet(self, mock_print):
        """Test printing analysis info in quiet mode."""
        args = Namespace(quiet=True)
        mock_analyzer = MagicMock()
        
        main.print_analysis_info(args, mock_analyzer)
        
        # Should not print anything in quiet mode
        mock_print.assert_not_called()
        
    @patch('builtins.print')
    @patch('os.path.getsize')
    def test_print_completion_info(self, mock_getsize, mock_print):
        """Test printing completion info."""
        mock_getsize.return_value = 1024 * 1024  # 1 MB
        args = Namespace(quiet=False)
        
        main.print_completion_info('report.txt', args)
        
        # Should have printed completion info
        assert mock_print.call_count > 3


class TestMainFunction:
    """Test cases for main function."""
    
    @patch('main.VideoAnalyzer')
    @patch('main.validate_arguments')
    @patch('main.setup_logging_from_args')
    @patch('main.print_analysis_info')
    @patch('main.print_completion_info')
    @patch('sys.argv', ['main.py', '--video', 'test.mp4'])
    @patch('os.path.exists', return_value=True)
    @patch('os.access', return_value=True)
    def test_main_success(self, mock_access, mock_exists, mock_print_completion, 
                         mock_print_analysis, mock_setup_logging, mock_validate, 
                         mock_analyzer_class):
        """Test successful main function execution."""
        # Mock analyzer
        mock_analyzer = MagicMock()
        mock_analyzer_class.return_value = mock_analyzer
        mock_analyzer.analyze.return_value = 'report.txt'
        
        result = main.main()
        
        assert result == 0
        mock_validate.assert_called_once()
        mock_analyzer.analyze.assert_called_once()
        
    @patch('main.VideoAnalyzer')
    @patch('main.validate_arguments')
    @patch('main.setup_logging_from_args')
    @patch('sys.argv', ['main.py', '--video', 'test.mp4'])
    @patch('os.path.exists', return_value=True)
    @patch('os.access', return_value=True)
    def test_main_analyzer_init_failure(self, mock_access, mock_exists, mock_setup_logging, 
                                       mock_validate, mock_analyzer_class):
        """Test main function with analyzer initialization failure."""
        from src.video_analyzer import VideoAnalysisError
        mock_analyzer_class.side_effect = VideoAnalysisError("Init failed")
        
        with patch('builtins.print'):
            result = main.main()
            
        assert result == 1
        
    @patch('main.VideoAnalyzer')
    @patch('main.validate_arguments')
    @patch('main.setup_logging_from_args')
    @patch('main.print_analysis_info')
    @patch('sys.argv', ['main.py', '--video', 'test.mp4'])
    @patch('os.path.exists', return_value=True)
    @patch('os.access', return_value=True)
    def test_main_analysis_failure(self, mock_access, mock_exists, mock_print_analysis, 
                                  mock_setup_logging, mock_validate, mock_analyzer_class):
        """Test main function with analysis failure."""
        from src.video_analyzer import VideoAnalysisError
        
        mock_analyzer = MagicMock()
        mock_analyzer_class.return_value = mock_analyzer
        mock_analyzer.analyze.side_effect = VideoAnalysisError("Analysis failed")
        
        with patch('builtins.print'):
            result = main.main()
            
        assert result == 1
        
    @patch('main.VideoAnalyzer')
    @patch('main.validate_arguments')
    @patch('main.setup_logging_from_args')
    @patch('main.print_analysis_info')
    @patch('sys.argv', ['main.py', '--video', 'test.mp4'])
    @patch('os.path.exists', return_value=True)
    @patch('os.access', return_value=True)
    def test_main_keyboard_interrupt(self, mock_access, mock_exists, mock_print_analysis, 
                                    mock_setup_logging, mock_validate, mock_analyzer_class):
        """Test main function with keyboard interrupt during analysis."""
        mock_analyzer = MagicMock()
        mock_analyzer_class.return_value = mock_analyzer
        mock_analyzer.analyze.side_effect = KeyboardInterrupt()
        
        with patch('builtins.print'):
            result = main.main()
            
        assert result == 130  # Standard SIGINT exit code
        
    @patch('sys.argv', ['main.py', '--video'])  # Missing video argument
    def test_main_argument_parsing_failure(self):
        """Test main function with argument parsing failure."""
        with patch('builtins.print'):
            with pytest.raises(SystemExit):
                main.main()
        
    @patch('main.load_custom_config')
    @patch('main.VideoAnalyzer')
    @patch('main.validate_arguments')
    @patch('main.setup_logging_from_args')
    @patch('main.print_analysis_info')
    @patch('main.print_completion_info')
    @patch('sys.argv', ['main.py', '--video', 'test.mp4', '--config', 'config.yaml', '--language', 'ru'])
    @patch('os.path.exists', return_value=True)
    @patch('os.access', return_value=True)
    def test_main_with_config_and_language(self, mock_access, mock_exists, mock_print_completion,
                                          mock_print_analysis, mock_setup_logging, mock_validate,
                                          mock_analyzer_class, mock_load_config):
        """Test main function with custom config and language override."""
        mock_load_config.return_value = {'visual': {'model': 'custom_model'}}
        
        mock_analyzer = MagicMock()
        mock_analyzer_class.return_value = mock_analyzer
        mock_analyzer.analyze.return_value = 'report.txt'
        
        result = main.main()
        
        assert result == 0
        
        # Check that analyzer was initialized with modified config
        call_args = mock_analyzer_class.call_args
        config = call_args[1]['config']
        assert config['audio']['language'] == 'ru'