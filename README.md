# Video Content Analyzer

Комплексная система анализа видеофайлов с поддержкой многоязычного распознавания речи, анализа визуального контента и генерации текстовых отчетов.

## 🚀 Быстрый старт

### 🔍 Сначала проверьте систему:
```bash
python check_system.py
```

### Самые простые команды:

**YouTube видео:**
```bash
python main.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
```

**Локальный файл:**
```bash
python main.py video.mp4
```

**С дополнительными опциями:**
```bash
python main.py "https://youtu.be/example" --detailed --language ru
```

## ✨ Что происходит при запуске:

1. **🔍 Определение типа** - система автоматически определяет YouTube URL или локальный файл
2. **⬇️ Скачивание** (для YouTube) - с реальным прогресс-баром
3. **📁 Загрузка видео** - проверка и валидация файла
4. **👁️ Анализ визуального контента** - описание каждого кадра с BLIP-2
5. **🎤 Распознавание речи** - многоязычная транскрипция с Whisper
6. **📊 Извлечение метаданных** - техническая информация о видео
7. **📝 Генерация резюме** - создание отчета с GPT-4 (если есть API ключ)
8. **💾 Сохранение отчета** - полный текстовый отчет
9. **🗑️ Очистка** - удаление временных файлов

## Возможности

- 🎥 Анализ визуального содержимого видео с использованием BLIP-2
- 🎤 Многоязычное распознавание речи (99+ языков через Whisper)
- 📊 Извлечение метаданных и технической информации
- 📝 Генерация структурированных текстовых отчетов
- 🌍 Поддержка языков: русский, украинский, белорусский, польский, китайский, японский, английский и другие
- 📺 Поддержка YouTube ссылок
- 📊 Реальные прогресс-бары для всех этапов

## 💻 Системные требования

> 📋 **Детальные требования:** [SYSTEM_REQUIREMENTS_UA.md](SYSTEM_REQUIREMENTS_UA.md) (українською)

### Минимальные требования (легкий режим):
- **Процессор**: Intel Core i3 / AMD Ryzen 3 или аналогичный (2+ ядра)
- **Оперативная память**: 4GB RAM
- **Свободное место**: 2GB (для моделей и временных файлов)
- **Python**: 3.9+
- **FFmpeg**: установлен в системе

### Рекомендуемые требования (полный режим):
- **Процессор**: Intel Core i5 / AMD Ryzen 5 или лучше (4+ ядра)
- **Оперативная память**: 8GB+ RAM
- **Свободное место**: 15GB (для больших AI моделей)
- **Видеокарта**: CUDA-совместимый GPU с 4GB+ VRAM (опционально)
- **OpenAI API ключ**: для генерации резюме

### Оптимальные требования (максимальная производительность):
- **Процессор**: Intel Core i7 / AMD Ryzen 7 или лучше (8+ ядер)
- **Оперативная память**: 16GB+ RAM
- **Свободное место**: 25GB+
- **Видеокарта**: RTX 3060 / RTX 4060 или лучше (8GB+ VRAM)

### 🔧 Режимы работы по мощности системы:

**Слабый компьютер (2-4GB RAM):**
```bash
# Используется конфигурация config/config.yaml с:
# - whisper_model: "tiny" (39MB)
# - visual.model: "none" (без AI анализа изображений)
# - device: "cpu"
python main.py "youtube_url"
```

**Средний компьютер (4-8GB RAM):**
```bash
# Можно использовать базовую модель Whisper
# Отредактируйте config/config.yaml:
# - whisper_model: "base" (142MB)
python main.py "youtube_url" --detailed
```

**Мощный компьютер (8GB+ RAM, GPU):**
```bash
# Полный режим с AI анализом изображений
# Отредактируйте config/config.yaml:
# - whisper_model: "small" или "medium"
# - visual.model: "Salesforce/blip2-opt-2.7b"
# - device: "cuda"
python main.py "youtube_url" --detailed
```

## Установка

### 🔍 Проверка системы

Перед установкой проверьте вашу систему:

```bash
# Автоматическая проверка системы
python check_system.py

# Или ручная проверка:
# Проверить версию Python
python --version

# Проверить доступную память (если psutil установлен)
python -c "import psutil; print(f'RAM: {psutil.virtual_memory().total // (1024**3)}GB')"

# Проверить наличие CUDA (если torch установлен)
python -c "import torch; print(f'CUDA доступна: {torch.cuda.is_available()}')"
```

### 📦 Установка зависимостей

### 📦 Установка зависимостей

**Для слабых систем (минимальная установка):**
```bash
pip install -r requirements-minimal.txt
```

**Для полной функциональности:**
```bash
pip install -r requirements.txt
```

**Если возникают ошибки с openai-whisper:**
```bash
# Сначала обновите pip и setuptools
pip install --upgrade pip setuptools wheel

# Затем установите зависимости по одной
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install openai-whisper
pip install -r requirements.txt
```

2. Установите FFmpeg (если еще не установлен):
- **Windows**: Скачайте с https://ffmpeg.org/download.html
- **macOS**: `brew install ffmpeg`
- **Linux**: `sudo apt-get install ffmpeg`

3. Настройте API ключ (опционально):
```bash
cp .env.example .env
# Отредактируйте .env и добавьте ваш OPENAI_API_KEY
```

## Использование

### 🎯 Основные команды:

```bash
# YouTube видео
python main.py "https://www.youtube.com/watch?v=example"

# Локальный файл
python main.py video.mp4

# Детальный анализ
python main.py "youtube_url" --detailed

# Указать язык
python main.py "youtube_url" --language ru

# Сохранить в конкретный файл
python main.py "youtube_url" --output my_report.txt

# Сохранить скачанное видео
python main.py "youtube_url" --keep-video
```

### 📋 Все параметры:

- `--detailed` или `-d`: Детальный анализ (больше кадров)
- `--language` или `-l`: Язык транскрипции (ru, uk, en, etc.)
- `--output` или `-o`: Путь для сохранения отчета
- `--keep-video`: Сохранить скачанное YouTube видео
- `--config` или `-c`: Путь к файлу конфигурации
- `--verbose` или `-V`: Подробные логи
- `--quiet` или `-q`: Тихий режим

### 🎬 Поддерживаемые форматы:

**Локальные файлы:**
- `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`

**YouTube ссылки:**
- `https://www.youtube.com/watch?v=VIDEO_ID`
- `https://youtu.be/VIDEO_ID`
- `https://www.youtube.com/embed/VIDEO_ID`

## Примеры

### Базовые примеры:
```bash
# Анализ YouTube видео
python main.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

# Анализ локального файла
python main.py sample.mp4

# Детальный анализ с русским языком
python main.py "https://youtu.be/example" --detailed --language ru
```

### Продвинутые примеры:
```bash
# Полный анализ с сохранением всего
python main.py "https://www.youtube.com/watch?v=example" \
  --detailed \
  --language uk \
  --output ukrainian_video_analysis.txt \
  --keep-video \
  --verbose

# Быстрый тихий анализ
python main.py "https://youtu.be/example" --quiet --output report.txt
```

## 📊 Что вы получите

**Полный текстовый отчет содержит:**
- 📊 Метаданные видео (разрешение, длительность, кодеки)
- 🎬 Описания ключевых кадров с временными метками
- 🎤 Полная транскрипция речи по сегментам
- 📝 Резюме содержимого (если есть OpenAI API ключ)
- ⏰ Хронологическая лента событий
- 🔑 Ключевые моменты и темы

**Пример отчета:**
```
=== АНАЛИЗ ВИДЕО ===
Файл: sample.mp4
Длительность: 00:05:23
Разрешение: 1920x1080

=== ВИЗУАЛЬНЫЙ АНАЛИЗ ===
00:00:05 - Человек говорит в камеру в офисе
00:00:15 - Показ презентации на экране
...

=== ТРАНСКРИПЦИЯ ===
00:00:02-00:00:08: "Привет, сегодня мы поговорим о..."
00:00:08-00:00:15: "Первый пункт нашей презентации..."
...

=== РЕЗЮМЕ ===
Видео представляет собой презентацию о...
```

## Конфигурация

Настройки находятся в `config/config.yaml`. Основные параметры:

- `video.frame_sampling_rate`: Интервал извлечения кадров (секунды)
- `audio.whisper_model`: Размер модели Whisper (tiny/base/small/medium/large)
- `summarization.model`: Модель для генерации резюме
- `output.overwrite`: Перезаписывать существующие файлы

## Структура проекта

```
video-content-analyzer/
├── src/                    # Исходный код
├── tests/                  # Тесты
├── config/                 # Конфигурационные файлы
│   └── config.yaml
├── requirements.txt        # Зависимости Python
├── .env.example           # Пример переменных окружения
└── README.md              # Документация
```

## Разработка

Запуск тестов:
```bash
pytest tests/
```

Запуск тестов с покрытием:
```bash
pytest --cov=src tests/
```

## Лицензия

MIT License
