#!/usr/bin/env python3
"""
Скрипт для проверки системных требований Video Content Analyzer
"""

import sys
import platform
import subprocess
import importlib.util

def check_python_version():
    """Проверка версии Python"""
    version = sys.version_info
    print(f"🐍 Python версия: {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 9:
        print("✅ Python версия подходит")
        return True
    else:
        print("❌ Требуется Python 3.9 или новее")
        return False

def check_memory():
    """Проверка доступной памяти"""
    try:
        import psutil
        memory = psutil.virtual_memory()
        total_gb = memory.total // (1024**3)
        available_gb = memory.available // (1024**3)
        
        print(f"💾 Оперативная память:")
        print(f"   Всего: {total_gb}GB")
        print(f"   Доступно: {available_gb}GB")
        
        if total_gb >= 8:
            print("✅ Памяти достаточно для полного режима")
            return "full"
        elif total_gb >= 4:
            print("⚠️  Памяти достаточно для базового режима")
            return "basic"
        else:
            print("❌ Недостаточно памяти (минимум 4GB)")
            return "insufficient"
    except ImportError:
        print("⚠️  Не удалось проверить память (psutil не установлен)")
        return "unknown"

def check_disk_space():
    """Проверка свободного места на диске"""
    try:
        import shutil
        free_bytes = shutil.disk_usage('.').free
        free_gb = free_bytes // (1024**3)
        
        print(f"💿 Свободное место на диске: {free_gb}GB")
        
        if free_gb >= 15:
            print("✅ Места достаточно для полного режима")
            return "full"
        elif free_gb >= 5:
            print("⚠️  Места достаточно для базового режима")
            return "basic"
        else:
            print("❌ Недостаточно места (минимум 5GB)")
            return "insufficient"
    except Exception as e:
        print(f"⚠️  Не удалось проверить место на диске: {e}")
        return "unknown"

def check_ffmpeg():
    """Проверка установки FFmpeg"""
    try:
        result = subprocess.run(['ffmpeg', '-version'], 
                              capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            version_line = result.stdout.split('\n')[0]
            print(f"🎬 FFmpeg: {version_line}")
            print("✅ FFmpeg установлен")
            return True
        else:
            print("❌ FFmpeg не найден")
            return False
    except (subprocess.TimeoutExpired, FileNotFoundError):
        print("❌ FFmpeg не установлен или недоступен")
        print("   Установите FFmpeg: https://ffmpeg.org/download.html")
        return False

def check_gpu():
    """Проверка поддержки GPU"""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            memory_gb = torch.cuda.get_device_properties(0).total_memory // (1024**3)
            
            print(f"🎮 GPU: {gpu_name}")
            print(f"   Память: {memory_gb}GB")
            print(f"   Устройств: {gpu_count}")
            print("✅ CUDA поддерживается")
            return True
        else:
            print("⚠️  CUDA недоступна (будет использоваться CPU)")
            return False
    except ImportError:
        print("⚠️  PyTorch не установлен (невозможно проверить GPU)")
        return False

def check_dependencies():
    """Проверка основных зависимостей"""
    dependencies = [
        ('opencv-python', 'cv2'),
        ('numpy', 'numpy'),
        ('tqdm', 'tqdm'),
        ('requests', 'requests'),
        ('PyYAML', 'yaml'),
    ]
    
    print("📦 Проверка зависимостей:")
    all_ok = True
    
    for package_name, import_name in dependencies:
        if importlib.util.find_spec(import_name):
            print(f"   ✅ {package_name}")
        else:
            print(f"   ❌ {package_name} не установлен")
            all_ok = False
    
    return all_ok

def get_recommendation(memory_status, disk_status, has_gpu, has_ffmpeg):
    """Получить рекомендацию по конфигурации"""
    print("\n🎯 РЕКОМЕНДАЦИИ:")
    
    if not has_ffmpeg:
        print("❌ Сначала установите FFmpeg!")
        return
    
    if memory_status == "insufficient" or disk_status == "insufficient":
        print("❌ Система не подходит для работы анализатора")
        return
    
    if memory_status == "full" and disk_status == "full" and has_gpu:
        print("🚀 Ваша система подходит для ПОЛНОГО режима!")
        print("   Можете использовать все AI модели и GPU ускорение")
        print("   Отредактируйте config/config.yaml:")
        print("   - whisper_model: 'small' или 'medium'")
        print("   - visual.model: 'Salesforce/blip2-opt-2.7b'")
        print("   - device: 'cuda'")
    
    elif memory_status in ["full", "basic"] and disk_status in ["full", "basic"]:
        print("⚡ Ваша система подходит для БАЗОВОГО режима!")
        print("   Используйте легкие модели (текущая конфигурация подходит)")
        print("   - whisper_model: 'tiny' или 'base'")
        print("   - visual.model: 'none' (отключен)")
        print("   - device: 'cpu'")
    
    print(f"\n📋 Команда для запуска:")
    print(f"   python main.py \"https://www.youtube.com/watch?v=example\"")

def main():
    """Основная функция"""
    print("🔍 ПРОВЕРКА СИСТЕМНЫХ ТРЕБОВАНИЙ")
    print("=" * 50)
    
    print(f"💻 Операционная система: {platform.system()} {platform.release()}")
    print(f"🏗️  Архитектура: {platform.machine()}")
    print()
    
    # Проверки
    python_ok = check_python_version()
    print()
    
    memory_status = check_memory()
    print()
    
    disk_status = check_disk_space()
    print()
    
    ffmpeg_ok = check_ffmpeg()
    print()
    
    gpu_ok = check_gpu()
    print()
    
    deps_ok = check_dependencies()
    print()
    
    # Рекомендации
    get_recommendation(memory_status, disk_status, gpu_ok, ffmpeg_ok)

if __name__ == "__main__":
    main()