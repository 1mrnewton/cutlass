<p align="center">
  <img src="../../assets/app-icon.PNG" alt="Cutlass" width="112">
</p>

<h1 align="center">Cutlass</h1>

<p align="center">
  <b>Бесплатный видеоредактор с открытым исходным кодом и ассистентом, с которым можно говорить.</b><br>
  Для macOS, Windows и Linux.
</p>

<p align="center">
  <a href="https://github.com/1mrnewton/cutlass/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/1mrnewton/cutlass?style=flat-square&label=release"></a>
  <a href="https://github.com/1mrnewton/cutlass/actions/workflows/ci.yml"><img alt="Build status" src="https://img.shields.io/github/actions/workflow/status/1mrnewton/cutlass/ci.yml?branch=main&style=flat-square&label=build"></a>
  <a href="#license"><img alt="License: MIT or Apache-2.0" src="https://img.shields.io/badge/license-MIT%20%7C%20Apache--2.0-blue?style=flat-square"></a>
</p>

<p align="center">
  <a href="#download">Скачать</a> ·
  <a href="#what-you-can-do">Возможности</a> ·
  <a href="#the-assistant">Ассистент</a> ·
  <a href="#formats">Форматы</a> ·
  <a href="#build-from-source">Сборка</a> ·
  <a href="#not-here-yet">Чего пока нет</a> ·
  <a href="https://cutlass.sh">Сайт</a>
</p>

[English](../../README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Italiano](README.it.md) · **Русский** · [العربية](README.ar.md) · [हिन्दी](README.hi.md) · [Bahasa Indonesia](README.id.md)

Cutlass — это видеоредактор с таймлайном. Добавьте видео, звук и изображения, нарежьте их на дорожках, добавьте текст, эффекты и цвет и экспортируйте готовое видео. Каждый шаг можно сделать вручную, а можно описать монтаж простыми словами, и ассистент выполнит его на таймлайне, где вы сможете изменить результат или отменить его.

Он бесплатный. Нет ни учётной записи, ни водяного знака, ни загрузки в облако. Ваши материалы остаются на вашем диске, а инструменты с машинным обучением работают на вашем компьютере.

Кодеки под редактором — наши собственные. H.264, HEVC, AV1, ProRes, AAC, Opus и остальные написаны на Rust в этом репозитории. FFmpeg в состав Cutlass не входит.

<a name="download"></a>
## Скачать

| Система | Файл |
| --- | --- |
| macOS, Apple silicon | [Cutlass.dmg](https://github.com/1mrnewton/cutlass/releases/latest/download/Cutlass.dmg) |
| Windows, 64-разрядная | [Cutlass-setup.exe](https://github.com/1mrnewton/cutlass/releases/latest/download/Cutlass-setup.exe) |
| Linux, x86_64 | [Cutlass-x86_64.AppImage](https://github.com/1mrnewton/cutlass/releases/latest/download/Cutlass-x86_64.AppImage) |
| iPhone, iPad | [App Store](https://apps.apple.com/app/id6835591495) |
| Android | [Google Play](https://play.google.com/store/apps/details?id=com.scytheralpha.cutlassapp) |

На странице [релизов](https://github.com/1mrnewton/cutlass/releases) рядом с каждым файлом лежит контрольная сумма `.sha256`. После установки Cutlass сам проверяет, вышел ли новый релиз: пункт **Check for updates…** в меню.

Сборки пока не подписаны сертификатом разработчика, поэтому при первом запуске нужен ещё один шаг:

- **macOS:** откройте приложение один раз, затем разрешите его в System Settings › Privacy & Security › **Open Anyway**.
- **Windows:** если SmartScreen остановит установщик, выберите **More info** › **Run anyway**.
- **Linux:** сделайте файл исполняемым командой `chmod +x Cutlass-x86_64.AppImage`, затем запустите его.

<a name="what-you-can-do"></a>
## Что можно делать

**Монтаж на таймлайне.** Дорожки видео, звука и текста. Разрезайте, подрезайте, закрывайте пробелы, делайте стоп-кадр, пускайте клип задом наперёд, отражайте, поворачивайте и кадрируйте. Объединяйте клипы в группы или сворачивайте их в составной клип и открывайте его позже. Заменяйте клип, сохраняя его правки, или копируйте атрибуты одного клипа на другой. Тяжёлые материалы можно монтировать через прокси.

**Скорость и движение.** Задайте постоянную скорость или выберите кривую скорости и измените её форму, перетаскивая точки. Анимируйте клип ключевыми кадрами, перемещайте и удаляйте сразу несколько ключевых кадров. Готовые анимации появления, исчезновения и комбинированные можно применить сразу.

**Цвет.** Базовые настройки, HSL, кривые и цветовые круги. Загрузите LUT в формате `.cube` и сохраните под ним естественные оттенки кожи. 200 фильтров и корректирующие слои на таймлайне.

**Эффекты и переходы.** 200 эффектов, 180 переходов и 13 режимов наложения. Маскируйте клип линией, зеркалом, кругом, прямоугольником, сердцем или звездой. Уберите зелёный экран или щёлкните по объекту, чтобы вырезать его.

**Текст, субтитры и стикеры.** Текст со шрифтами, обводкой, тенью, фоном, выносками и эффектами, с анимацией появления, исчезновения или в цикле. Субтитры распознаются из звука клипа на вашем компьютере (пока только английский), а затем редактируются списком: перепечатайте строку, найдите и замените, выберите шаблон, задайте стиль отдельным словам и экспортируйте результат в файл SRT. Стикеры и фигуры лежат на таймлайне, как любой другой клип.

**Инструменты для изображения, которые работают на вашем компьютере.** Стабилизация, улучшение качества, подавление шума изображения, оптический поток для плавного замедления, смена освещения, автоматическое перекадрирование и размытие в движении. Ничего никуда не отправляется.

**Звук.** Громкость и плавные нарастание и затухание, извлечение звука из видео, синхронизация видео и аудио по их звуку и разметка ритма.

**Экспорт.** MP4 или MOV: весь таймлайн, диапазон или выбранные клипы. Также только звук, GIF или анимированный WebP. В macOS и Windows работу берут на себя аппаратные кодеки системы, когда это возможно, а переключатель в настройках их отключает.

<a name="the-assistant"></a>
## Ассистент

Скажите, что вам нужно, и ассистент отредактирует открытый проект теми же запросами, которые отправляет таймлайн. Каждое его изменение — один шаг отмены.

- **Он работает на вашем компьютере.** Ассистент общается со средой запуска моделей на вашем компьютере, например с [Ollama](https://ollama.com), сервером llama.cpp или LM Studio. Адрес и модель задаются в Settings › Assistant. На этом пути запрос не покидает ваш компьютер.
- **Он сначала спрашивает.** Всё, что отправило бы данные за пределы компьютера, ждёт вашего разрешения.
- **У него есть навыки.** Субтитры, удаление пауз, моушн-графика, демонстрация продукта и настройка проекта поставляются вместе с приложением, и он может вызывать инструменты серверов MCP, которые вы добавите.
- **Другие агенты тоже могут управлять Cutlass.** `cutlass mcp /path/to/project` предоставляет те же инструменты через stdio без окна, поэтому Claude или любой клиент MCP может читать и редактировать проект.

<a name="formats"></a>
## Форматы

Декодеры и кодировщики ниже — это код на Rust в [`crates/codecs`](../../crates/codecs) и [`crates/containers`](../../crates/containers), проверенный по FFmpeg как по внешнему эталону. В README каждого крейта написано, что он поддерживает и какова его скорость по сравнению с FFmpeg.

| | Открытие | Экспорт |
| --- | :---: | :---: |
| **Файлы** | MP4, MOV, M4V, M4A, WAV, AIFF, FLAC, Ogg, MP3 | MP4, MOV и только звук |
| **Видео** | H.264, HEVC, AV1, ProRes, VP8, MPEG-4, MPEG-2, Motion JPEG | H.264, ProRes, VP8, MPEG-4, MPEG-2, Motion JPEG. HEVC — через системный кодировщик в macOS и Windows |
| **Звук** | AAC, MP3, FLAC, ALAC, Opus, Vorbis, AC-3, E-AC-3, PCM | AAC, MP3, FLAC, ALAC, Opus, Vorbis, AC-3, E-AC-3, PCM |
| **Изображения** | JPEG, PNG, WebP, GIF, анимированные или неподвижные | GIF, анимированный WebP |

<a name="build-from-source"></a>
## Сборка из исходного кода

Нужны стабильный набор инструментов [Rust](https://rustup.rs) и компилятор C. В Linux также нужны заголовочные файлы GTK и ALSA:

```sh
sudo apt-get install libgtk-3-dev libasound2-dev
```

Затем:

```sh
git clone https://github.com/1mrnewton/cutlass
cd cutlass
cargo run --release -p cutlass
```

Проверки, которые запускает CI (для последней нужен [cargo-nextest](https://nexte.st)):

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo nextest run --workspace
```

<a name="not-here-yet"></a>
## Чего пока нет

Cutlass ещё молод. В приложении функция, которая нарисована, но ещё не сделана, затемнена и помечена **Later**, так что вы всегда знаете, что работает. Самые большие пробелы на сегодня:

- **Больше контейнеров.** Файлы MKV, WebM, AVI и MPEG-TS пока не открываются.
- **Инструменты для голоса.** Шумоподавление, улучшение голоса, нормализация громкости, выделение голоса и синтез речи из текста.
- **Генеративные инструменты.** Удаление, расширение и стилизация с помощью ИИ.
- **Трекинг.** Текст, стикеры и маски, которые следуют за объектом.
- **Субтитры на других языках.**
- **Облачная модель для ассистента.** Сейчас он использует локальную модель.
- **Телефоны.** Приложения для iOS и Android лежат в [`apps`](../../apps) и используют то же ядро на Rust, но пока умеют меньше настольной версии.

Сообщение об ошибке вместе с файлом, который её вызвал, — самое полезное, что вы можете прислать. [Откройте issue](https://github.com/1mrnewton/cutlass/issues).

## Как устроен код

| Папка | Что в ней |
| --- | --- |
| [`apps/desktop`](../../apps/desktop) | Настольный редактор, окно на egui. Собирает исполняемый файл `cutlass` |
| [`apps/ios`](../../apps/ios), [`apps/android`](../../apps/android) | Приложения для телефонов на SwiftUI и Kotlin Compose. Они обращаются к ядру на Rust через `crates/ffi` |
| [`crates/model`](../../crates/model), [`crates/session`](../../crates/session), [`crates/editor`](../../crates/editor) | Проект, запросы на правку с отменой и поведение редактора, общее для всех приложений |
| [`crates/eval`](../../crates/eval), [`crates/engine`](../../crates/engine), [`crates/render`](../../crates/render), [`crates/playback`](../../crates/playback), [`crates/export`](../../crates/export) | Превращение проекта и момента времени в кадр и его звук для предпросмотра и экспорта |
| [`crates/codecs`](../../crates/codecs), [`crates/containers`](../../crates/containers) | По одному крейту на каждый кодек и каждый формат файла |
| [`crates/platform-apple`](../../crates/platform-apple), [`crates/platform-windows`](../../crates/platform-windows) | Аппаратные кодеки системы |
| [`crates/effects`](../../crates/effects), [`crates/text`](../../crates/text), [`crates/captions`](../../crates/captions) | Фильтры, эффекты, переходы, маски, цвет, текст и субтитры |
| [`crates/vision`](../../crates/vision), [`crates/transcription`](../../crates/transcription) | Модели для изображения и для речи, работающие на устройстве |
| [`crates/agent`](../../crates/agent) | Ассистент: его инструменты, навыки и MCP |

## Участие в проекте

Пользуйтесь Cutlass на настоящих материалах и рассказывайте нам, где он ломается. [Формы issue](https://github.com/1mrnewton/cutlass/issues/new/choose) охватывают ошибки, новые функции, производительность и файлы, которые не открываются.

Отправляете код? Сначала запустите три проверки выше. Общие крейты не зависят ни от одной платформы, поэтому одна и та же правка работает и на компьютере, и на телефоне.

<a name="license"></a>
## Лицензия

Cutlass бесплатен по любой из двух лицензий. Выберите одну.

* [Apache License 2.0](../../LICENSE-APACHE)
* [MIT License](../../LICENSE-MIT)

Copyright (c) 2026 1mrnewton

