#!/usr/bin/env python3
"""
Video Content Analyzer - Command Line Interface

This script provides a command-line interface for analyzing video files
to extract visual content, transcribe audio, and generate comprehensive reports.
Supports both local video files and YouTube URLs.
"""

import argparse
import sys
import os
import logging
from pathlib import Path

# Add src directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.video_analyzer import VideoAnalyzer, VideoAnalysisError
from src.logging_config import setup_logging
from src.youtube_downloader import YouTubeDownloader, YouTubeDownloadError, is_youtube_url


def create_parser() -> argparse.ArgumentParser:
    """
    Create and configure the argument parser.
    
    Returns:
        argparse.ArgumentParser: Configured argument parser
    """
    parser = argparse.ArgumentParser(
        prog='video-analyzer',
        description='Analyze video files or YouTube videos to extract visual content, transcribe audio, and generate comprehensive reports.',
        epilog='''
Examples:
  # YouTube video (simple)
  %(prog)s "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
  
  # Local video file
  %(prog)s sample.mp4
  
  # With options
  %(prog)s "https://youtu.be/dQw4w9WgXcQ" --detailed --language ru
        ''',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Main argument - can be positional or with --video flag
    parser.add_argument(
        'video_input',
        nargs='?',
        type=str,
        help='Path to video file OR YouTube URL'
    )
    
    # Alternative way with --video flag (for backward compatibility)
    parser.add_argument(
        '--video', '-v',
        type=str,
        help='Path to video file OR YouTube URL (alternative to positional argument)'
    )
    
    # Optional arguments
    parser.add_argument(
        '--output', '-o',
        type=str,
        help='Path for the output analysis report (default: auto-generated)'
    )
    
    parser.add_argument(
        '--detailed', '-d',
        action='store_true',
        help='Enable detailed analysis mode (more frames, deeper descriptions)'
    )
    
    parser.add_argument(
        '--language', '-l',
        type=str,
        help='Language for transcription: ru, uk, en, etc. (default: auto-detect)'
    )
    
    parser.add_argument(
        '--config', '-c',
        type=str,
        help='Path to custom configuration file (YAML format)'
    )
    
    parser.add_argument(
        '--keep-video',
        action='store_true',
        help='Keep downloaded YouTube video after analysis'
    )
    
    parser.add_argument(
        '--verbose', '-V',
        action='store_true',
        help='Enable verbose logging'
    )
    
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Suppress all output except errors'
    )
    
    parser.add_argument(
        '--version',
        action='version',
        version='%(prog)s 1.0.0'
    )
    
    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    """
    Validate command line arguments.
    
    Args:
        args (argparse.Namespace): Parsed command line arguments
        
    Raises:
        SystemExit: If validation fails
    """
    # Determine video input (positional or --video flag)
    video_input = args.video_input or args.video
    
    if not video_input:
        print("Error: Please provide a video file path or YouTube URL", file=sys.stderr)
        print("Usage: python main.py <video_file_or_youtube_url>", file=sys.stderr)
        print("   or: python main.py --video <video_file_or_youtube_url>", file=sys.stderr)
        sys.exit(1)
    
    # Store the video input back to args for consistency
    args.video = video_input
    
    # Check if it's a YouTube URL or local file
    if is_youtube_url(args.video):
        # For YouTube URLs, just validate the URL format
        if not args.quiet:
            print(f"✓ Detected YouTube URL: {args.video}")
    else:
        # For local files, check existence and readability
        if not os.path.exists(args.video):
            print(f"Error: Video file not found: {args.video}", file=sys.stderr)
            sys.exit(1)
            
        if not os.access(args.video, os.R_OK):
            print(f"Error: Cannot read video file: {args.video}", file=sys.stderr)
            sys.exit(1)
            
        # Check video file extension
        video_path = Path(args.video)
        supported_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
        if video_path.suffix.lower() not in supported_extensions:
            print(f"Warning: File extension '{video_path.suffix}' may not be supported.", file=sys.stderr)
            print(f"Supported formats: {', '.join(supported_extensions)}", file=sys.stderr)
        
    # Check if config file exists (if specified)
    if args.config and not os.path.exists(args.config):
        print(f"Error: Configuration file not found: {args.config}", file=sys.stderr)
        sys.exit(1)
        
    # Check for conflicting verbosity options
    if args.verbose and args.quiet:
        print("Error: Cannot use both --verbose and --quiet options", file=sys.stderr)
        sys.exit(1)
        
    # Validate output directory (if output path specified)
    if args.output:
        output_dir = os.path.dirname(os.path.abspath(args.output))
        if not os.path.exists(output_dir):
            try:
                os.makedirs(output_dir, exist_ok=True)
            except OSError as e:
                print(f"Error: Cannot create output directory: {e}", file=sys.stderr)
                sys.exit(1)


def download_youtube_video(url: str, quiet: bool = False) -> str:
    """
    Download video from YouTube URL.
    
    Args:
        url (str): YouTube URL
        quiet (bool): Suppress output messages
        
    Returns:
        str: Path to downloaded video file
        
    Raises:
        SystemExit: If download fails
    """
    try:
        downloader = YouTubeDownloader(quiet=quiet)
        
        if not quiet:
            print("🔍 Getting video information...")
        
        # Get video info first
        video_info = downloader.get_video_info(url)
        
        if not quiet:
            print(f"📹 Title: {video_info['title']}")
            print(f"⏱️  Duration: {video_info['duration']} seconds")
            print(f"👤 Uploader: {video_info['uploader']}")
            print("⬇️  Starting download...")
        
        # Download the video
        video_path = downloader.download(url)
        
        if not quiet:
            print(f"✅ Video saved to: {video_path}")
            
        return video_path
        
    except YouTubeDownloadError as e:
        print(f"Error downloading YouTube video: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error downloading video: {e}", file=sys.stderr)
        sys.exit(1)


def load_custom_config(config_path: str) -> dict:
    """
    Load custom configuration from file.
    
    Args:
        config_path (str): Path to configuration file
        
    Returns:
        dict: Configuration dictionary
        
    Raises:
        SystemExit: If configuration loading fails
    """
    try:
        import yaml
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
            if config is None:
                config = {}
            return config
    except ImportError:
        print("Error: PyYAML is required to load configuration files", file=sys.stderr)
        print("Install it with: pip install PyYAML", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error loading configuration file: {e}", file=sys.stderr)
        sys.exit(1)


def setup_logging_from_args(args: argparse.Namespace) -> None:
    """
    Setup logging based on command line arguments.
    
    Args:
        args (argparse.Namespace): Parsed command line arguments
    """
    if args.quiet:
        log_level = logging.ERROR
    elif args.verbose:
        log_level = logging.DEBUG
    else:
        log_level = logging.INFO
        
    setup_logging(level=log_level)


def print_analysis_info(args: argparse.Namespace, analyzer: VideoAnalyzer, video_path: str) -> None:
    """
    Print analysis information before starting.
    
    Args:
        args (argparse.Namespace): Parsed command line arguments
        analyzer (VideoAnalyzer): VideoAnalyzer instance
        video_path (str): Path to video file (local or downloaded)
    """
    if args.quiet:
        return
        
    print("=" * 60)
    print("VIDEO CONTENT ANALYZER")
    print("=" * 60)
    
    if is_youtube_url(args.video):
        print(f"YouTube URL: {args.video}")
        print(f"Downloaded to: {video_path}")
    else:
        print(f"Video file: {args.video}")
    
    if args.output:
        print(f"Output file: {args.output}")
    else:
        print("Output file: Auto-generated")
        
    print(f"Analysis mode: {'Detailed' if args.detailed else 'Quick'}")
    
    if args.language:
        if args.language.lower() == 'auto':
            print("Language: Auto-detection")
        else:
            print(f"Language: {args.language}")
    else:
        print("Language: Auto-detection")
        
    # Print analyzer stats
    stats = analyzer.get_analysis_stats()
    print(f"Visual model: {stats.get('visual_model', 'Unknown')}")
    print(f"Audio model: {stats.get('audio_model', 'Unknown')}")
    print(f"Summarization: {'Enabled' if stats.get('summarization_available') else 'Disabled (no API key)'}")
    print("=" * 60)
    print()


def print_completion_info(result_path: str, args: argparse.Namespace) -> None:
    """
    Print completion information after analysis.
    
    Args:
        result_path (str): Path to generated report
        args (argparse.Namespace): Parsed command line arguments
    """
    if args.quiet:
        return
        
    print()
    print("=" * 60)
    print("ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print(f"Report saved to: {result_path}")
    
    # Print file size
    try:
        file_size = os.path.getsize(result_path)
        if file_size < 1024:
            size_str = f"{file_size} bytes"
        elif file_size < 1024 * 1024:
            size_str = f"{file_size / 1024:.1f} KB"
        else:
            size_str = f"{file_size / (1024 * 1024):.1f} MB"
        print(f"Report size: {size_str}")
    except OSError:
        pass
        
    print("=" * 60)


def main() -> int:
    """
    Main entry point for the CLI application.
    
    Returns:
        int: Exit code (0 for success, non-zero for error)
    """
    downloaded_video_path = None
    
    try:
        # Parse command line arguments
        parser = create_parser()
        args = parser.parse_args()
        
        # Setup logging
        setup_logging_from_args(args)
        
        # Validate arguments
        validate_arguments(args)
        
        # Handle YouTube URL or local file
        if is_youtube_url(args.video):
            video_path = download_youtube_video(args.video, args.quiet)
            downloaded_video_path = video_path  # Keep track for cleanup
        else:
            video_path = args.video
        
        # Load configuration
        config = None
        if args.config:
            config = load_custom_config(args.config)
            
        # Override language in config if specified
        if args.language:
            if config is None:
                config = {}
            if 'audio' not in config:
                config['audio'] = {}
            # Convert language to string and handle 'auto' case
            lang_value = str(args.language).lower()
            config['audio']['language'] = None if lang_value == 'auto' else args.language
            
        # Initialize analyzer
        try:
            analyzer = VideoAnalyzer(config=config)
        except VideoAnalysisError as e:
            print(f"Error initializing analyzer: {e}", file=sys.stderr)
            return 1
            
        # Print analysis information
        print_analysis_info(args, analyzer, video_path)
        
        # Perform analysis
        try:
            result_path = analyzer.analyze(
                video_path=video_path,
                output_path=args.output,
                detailed=args.detailed
            )
        except VideoAnalysisError as e:
            print(f"Error during analysis: {e}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("\nAnalysis interrupted by user", file=sys.stderr)
            return 130  # Standard exit code for SIGINT
        except Exception as e:
            print(f"Unexpected error during analysis: {e}", file=sys.stderr)
            return 1
            
        # Print completion information
        print_completion_info(result_path, args)
        
        return 0
        
    except KeyboardInterrupt:
        print("\nOperation interrupted by user", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        return 1
    finally:
        # Cleanup downloaded video if requested
        if downloaded_video_path and not args.keep_video:
            try:
                downloader = YouTubeDownloader()
                downloader.cleanup(downloaded_video_path)
                if not args.quiet:
                    print(f"Cleaned up downloaded video: {downloaded_video_path}")
            except Exception as e:
                if not args.quiet:
                    print(f"Warning: Could not cleanup downloaded video: {e}")


if __name__ == '__main__':
    sys.exit(main())