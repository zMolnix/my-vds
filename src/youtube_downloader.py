"""
YouTube Video Downloader

This module handles downloading videos from YouTube URLs using yt-dlp.
"""

import os
import tempfile
import logging
from pathlib import Path
from typing import Optional, Dict, Any
import re
import sys

try:
    import yt_dlp
except ImportError:
    yt_dlp = None

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

logger = logging.getLogger(__name__)


class YouTubeDownloadError(Exception):
    """Exception raised when YouTube download fails."""
    pass


class ProgressHook:
    """Progress hook for yt-dlp downloads."""
    
    def __init__(self, quiet: bool = False):
        self.quiet = quiet
        self.pbar = None
        
    def __call__(self, d):
        if self.quiet:
            return
            
        if d['status'] == 'downloading':
            if self.pbar is None and tqdm is not None:
                total_bytes = d.get('total_bytes') or d.get('total_bytes_estimate')
                if total_bytes:
                    self.pbar = tqdm(
                        total=total_bytes,
                        unit='B',
                        unit_scale=True,
                        desc="⬇️ Downloading"
                    )
            
            if self.pbar is not None:
                downloaded = d.get('downloaded_bytes', 0)
                if downloaded > 0:
                    self.pbar.n = downloaded
                    self.pbar.refresh()
                    
        elif d['status'] == 'finished':
            if self.pbar is not None:
                self.pbar.close()
                self.pbar = None
            if not self.quiet:
                print(f"✅ Download completed: {d['filename']}")


class YouTubeDownloader:
    """
    Downloads videos from YouTube URLs.
    """
    
    def __init__(self, output_dir: Optional[str] = None, quiet: bool = False):
        """
        Initialize YouTube downloader.
        
        Args:
            output_dir (Optional[str]): Directory to save downloaded videos.
                                      If None, uses system temp directory.
            quiet (bool): Suppress progress output
        """
        if yt_dlp is None:
            raise YouTubeDownloadError(
                "yt-dlp is not installed. Install it with: pip install yt-dlp"
            )
            
        self.output_dir = output_dir or tempfile.gettempdir()
        self.quiet = quiet
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        
        # Configure yt-dlp options
        self.ydl_opts = {
            'format': 'best[ext=mp4]/best',  # Prefer mp4, fallback to best quality
            'outtmpl': os.path.join(self.output_dir, '%(title)s.%(ext)s'),
            'noplaylist': True,  # Download single video only
            'extractaudio': False,
            'audioformat': 'mp3',
            'quiet': True,  # Suppress yt-dlp output
            'no_warnings': True,
            'progress_hooks': [ProgressHook(quiet=quiet)],
        }
    
    def is_youtube_url(self, url: str) -> bool:
        """
        Check if the given string is a YouTube URL.
        
        Args:
            url (str): URL to check
            
        Returns:
            bool: True if it's a YouTube URL, False otherwise
        """
        youtube_patterns = [
            r'(?:https?://)?(?:www\.)?youtube\.com/watch\?v=[\w-]+',
            r'(?:https?://)?(?:www\.)?youtu\.be/[\w-]+',
            r'(?:https?://)?(?:www\.)?youtube\.com/embed/[\w-]+',
            r'(?:https?://)?(?:www\.)?youtube\.com/v/[\w-]+',
        ]
        
        return any(re.match(pattern, url) for pattern in youtube_patterns)
    
    def get_video_info(self, url: str) -> Dict[str, Any]:
        """
        Get video information without downloading.
        
        Args:
            url (str): YouTube URL
            
        Returns:
            Dict[str, Any]: Video information
            
        Raises:
            YouTubeDownloadError: If failed to get video info
        """
        if not self.is_youtube_url(url):
            raise YouTubeDownloadError(f"Invalid YouTube URL: {url}")
            
        try:
            with yt_dlp.YoutubeDL(self.ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                
                return {
                    'title': info.get('title', 'Unknown'),
                    'duration': info.get('duration', 0),
                    'uploader': info.get('uploader', 'Unknown'),
                    'upload_date': info.get('upload_date', 'Unknown'),
                    'view_count': info.get('view_count', 0),
                    'description': info.get('description', ''),
                    'url': url,
                    'video_id': info.get('id', ''),
                }
                
        except Exception as e:
            logger.error(f"Failed to get video info for {url}: {e}")
            raise YouTubeDownloadError(f"Failed to get video info: {e}")
    
    def download(self, url: str, custom_filename: Optional[str] = None) -> str:
        """
        Download video from YouTube URL.
        
        Args:
            url (str): YouTube URL
            custom_filename (Optional[str]): Custom filename (without extension)
            
        Returns:
            str: Path to downloaded video file
            
        Raises:
            YouTubeDownloadError: If download fails
        """
        if not self.is_youtube_url(url):
            raise YouTubeDownloadError(f"Invalid YouTube URL: {url}")
            
        logger.info(f"Downloading video from: {url}")
        
        # Configure output template
        ydl_opts = self.ydl_opts.copy()
        ydl_opts['progress_hooks'] = [ProgressHook(quiet=False)]  # Always show progress for downloads
        
        if custom_filename:
            ydl_opts['outtmpl'] = os.path.join(
                self.output_dir, 
                f"{custom_filename}.%(ext)s"
            )
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # Get video info first
                info = ydl.extract_info(url, download=False)
                
                # Determine output filename
                if custom_filename:
                    filename = f"{custom_filename}.mp4"
                else:
                    # Sanitize title for filename
                    title = info.get('title', 'video')
                    title = re.sub(r'[<>:"/\\|?*]', '_', title)
                    filename = f"{title}.mp4"
                
                output_path = os.path.join(self.output_dir, filename)
                
                # Update output template with final filename
                ydl_opts['outtmpl'] = output_path.replace('.mp4', '.%(ext)s')
                
                # Download the video
                with yt_dlp.YoutubeDL(ydl_opts) as ydl_download:
                    ydl_download.download([url])
                
                # Find the actual downloaded file (extension might differ)
                base_path = output_path.replace('.mp4', '')
                for ext in ['.mp4', '.webm', '.mkv', '.avi']:
                    potential_path = base_path + ext
                    if os.path.exists(potential_path):
                        logger.info(f"Video downloaded successfully: {potential_path}")
                        return potential_path
                
                # If no file found with expected extensions, look for any file
                # with the base name
                import glob
                pattern = base_path + '.*'
                matches = glob.glob(pattern)
                if matches:
                    logger.info(f"Video downloaded successfully: {matches[0]}")
                    return matches[0]
                
                raise YouTubeDownloadError("Downloaded file not found")
                
        except Exception as e:
            logger.error(f"Failed to download video from {url}: {e}")
            raise YouTubeDownloadError(f"Download failed: {e}")
    
    def cleanup(self, file_path: str) -> None:
        """
        Clean up downloaded file.
        
        Args:
            file_path (str): Path to file to delete
        """
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.info(f"Cleaned up downloaded file: {file_path}")
        except Exception as e:
            logger.warning(f"Failed to cleanup file {file_path}: {e}")


def is_youtube_url(url: str) -> bool:
    """
    Convenience function to check if a string is a YouTube URL.
    
    Args:
        url (str): URL to check
        
    Returns:
        bool: True if it's a YouTube URL, False otherwise
    """
    downloader = YouTubeDownloader()
    return downloader.is_youtube_url(url)