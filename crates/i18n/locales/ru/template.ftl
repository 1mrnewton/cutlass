# en: e57ff5f8
template-slot = Слот шаблона

# en: b6b1aa61
template-editable = Редактируется в шаблоне

# en: 9b08a59f
template-music-mark = Музыка шаблона

# en: c44184d6
template-takes = Принимает

# en: ec21feb0
template-takes-either = Фото или видео

# en: 390e12ad
template-takes-video = Только видео

# en: ef80d660
template-takes-photo = Только фото

# en: 276aa2f8
template-takes-sticker = Стикер или изображение

# en: 52fe349f
template-together = Заполнение

# en: 94b19cb9
template-alone = Отдельно

# en: 55c18557
template-group = Группа { $number }

# en: 5d48b870
template-new-media = Новые медиа

# en: 13242fd7
template-fill = Заполнить

# en: c5a1ed79
template-fit = Вписать

# en: 80481540
template-plays-sound = Воспроизводит свой звук

# en: 9f4f1cf9
template-cover = Обложка

# en: 67f659fd
template-first-frame = Первый кадр

# en: f8cfa183
template-length = { $seconds } с

# en: fecd7023
template-use-playhead = Взять под курсором

# en: bbb1df27
template-use-playhead-tip = Показывать для этого слота кадр под курсором воспроизведения

# en: 9f5cb70d
template-reset = Сбросить

# en: 4a77c3e1
template-slot-note = Тот, кто использует шаблон, поставит сюда свои медиа.

# en: bbaaf98d
template-slot-sticker-note = Тот, кто использует шаблон, поставит сюда свой стикер или своё изображение.

# en: be1b5bc7
template-mark-note = Отметьте этот клип, чтобы в шаблоне на его место можно было поставить другие медиа.

# en: 43fb0beb
template-editable-note = Тот, кто использует шаблон, сможет изменить эти слова.

# en: c73ca30b
template-music-note = Тот, кто использует шаблон, сможет заменить этот звук своим.

# en: 4fdf8805
template-save-title = Сохранить как шаблон

# en: d8691fec
template-heading = Шаблон

# en: 1fd64171
template-name = Название

# en: b8ff1fa2
template-category = Категория

# en: 6d4d75c5
template-save-none = Сначала отметьте в инспекторе хотя бы один клип как слот шаблона.

# en: 43d1827e
template-asks =
    { $count ->
        [one] Попросит заменить { $count } клип. Остальное останется таким, как вы сделали.
        [few] Попросит заменить { $count } клипа. Остальное останется таким, как вы сделали.
        [many] Попросит заменить { $count } клипов. Остальное останется таким, как вы сделали.
       *[other] Попросит заменить { $count } клипа. Остальное останется таким, как вы сделали.
    }

# en: 210d94c0
template-asks-kinds =
    { $count ->
        [one] Попросит заменить { $count } клип · { $kinds }. Остальное останется таким, как вы сделали.
        [few] Попросит заменить { $count } клипа · { $kinds }. Остальное останется таким, как вы сделали.
        [many] Попросит заменить { $count } клипов · { $kinds }. Остальное останется таким, как вы сделали.
       *[other] Попросит заменить { $count } клипа · { $kinds }. Остальное останется таким, как вы сделали.
    }

# en: df4da961
template-kind-video = видео

# en: b2214b52
template-kind-photo = фото

# en: e3606fc5
template-kind-sticker = стикер

# en: 9e8acae1
template-kind-text = текст

# en: 71b2cee9
template-kind-music = музыка

# en: 921955de
template-card-playhead = На карточке — кадр под курсором воспроизведения ({ $seconds } с)

# en: 66d8754a
template-people = Пользователи шаблона

# en: 910c3ad7
template-flexible = Можно добавлять и убирать клипы

# en: c1af81cc
template-own-sound = Новые клипы воспроизводят свой звук

# en: f60b6c58
template-freezes-follow = Стоп-кадры создаются из новых медиа

# en: 965d18db
template-tracks-follow = Стикеры и текст с отслеживанием следуют за новыми медиа

# en: 87ba3e77
template-save = Сохранить

# en: b28f6874
template-saved = Шаблон сохранён: { $name }

# en: 3426d055
template-add-file = Добавить из файла…

# en: 93fca04f
template-none = Шаблонов пока нет. Откройте проект, отметьте клипы в инспекторе как слоты шаблона и выберите Файл › Сохранить как шаблон.

# en: caee8d42
template-meta =
    { $count ->
        [one] { $shape } · { $seconds } с · { $count } клип
        [few] { $shape } · { $seconds } с · { $count } клипа
        [many] { $shape } · { $seconds } с · { $count } клипов
       *[other] { $shape } · { $seconds } с · { $count } клипа
    }

# en: 7e2768fa
template-meta-kinds =
    { $count ->
        [one] { $shape } · { $seconds } с · { $count } клип · { $kinds }
        [few] { $shape } · { $seconds } с · { $count } клипа · { $kinds }
        [many] { $shape } · { $seconds } с · { $count } клипов · { $kinds }
       *[other] { $shape } · { $seconds } с · { $count } клипа · { $kinds }
    }

# en: 859a67ba
template-strip-hide = Скрыть

# en: 56b1c6fa
template-tile-name = Заменить клип { $number }

# en: fa245e06
template-tile-video = Клип { $number }: заменить на видео не короче { $seconds } с

# en: 3143962e
template-tile-video-group =
    { $count ->
        [one] Клип { $number }: заменить на видео не короче { $seconds } с (заполняет { $count } клип)
        [few] Клип { $number }: заменить на видео не короче { $seconds } с (заполняет { $count } клипа)
        [many] Клип { $number }: заменить на видео не короче { $seconds } с (заполняет { $count } клипов)
       *[other] Клип { $number }: заменить на видео не короче { $seconds } с (заполняет { $count } клипа)
    }

# en: f57cfc8f
template-tile-photo = Клип { $number }: заменить на фото

# en: ba61e506
template-tile-photo-group =
    { $count ->
        [one] Клип { $number }: заменить на фото (заполняет { $count } клип)
        [few] Клип { $number }: заменить на фото (заполняет { $count } клипа)
        [many] Клип { $number }: заменить на фото (заполняет { $count } клипов)
       *[other] Клип { $number }: заменить на фото (заполняет { $count } клипа)
    }

# en: ed567408
template-tile-either = Клип { $number }: заменить на фото или видео не короче { $seconds } с

# en: baccb456
template-tile-either-group =
    { $count ->
        [one] Клип { $number }: заменить на фото или видео не короче { $seconds } с (заполняет { $count } клип)
        [few] Клип { $number }: заменить на фото или видео не короче { $seconds } с (заполняет { $count } клипа)
        [many] Клип { $number }: заменить на фото или видео не короче { $seconds } с (заполняет { $count } клипов)
       *[other] Клип { $number }: заменить на фото или видео не короче { $seconds } с (заполняет { $count } клипа)
    }

# en: 11a0770c
template-tile-sticker = Клип { $number }: заменить на стикер или изображение

# en: 9fd4599a
template-tile-sticker-group =
    { $count ->
        [one] Клип { $number }: заменить на стикер или изображение (заполняет { $count } клип)
        [few] Клип { $number }: заменить на стикер или изображение (заполняет { $count } клипа)
        [many] Клип { $number }: заменить на стикер или изображение (заполняет { $count } клипов)
       *[other] Клип { $number }: заменить на стикер или изображение (заполняет { $count } клипа)
    }

# en: 821d12d9
template-no-slots = В этом шаблоне нет клипов для замены.

# en: 4243cfad
template-all-replaced = Все клипы заменены.

# en: 899143f4
template-left =
    { $count ->
        [one] Осталось заменить { $count } клип.
        [few] Осталось заменить { $count } клипа.
        [many] Осталось заменить { $count } клипов.
       *[other] Осталось заменить { $count } клипа.
    }

# en: 624a18f0
template-strip-show = Показать клипы

# en: a298e517
template-preprocess = Подготовить

# en: edbbf820
template-preprocess-tip = Отрисовать клип заранее, чтобы он плавно воспроизводился в окне просмотра

# en: 32ab9533
template-preprocessed = Подготовлено: в окне просмотра клип воспроизводится из одного файла.

# en: 5f4b493d
template-places = Клипы

# en: 9c79cbb2
template-place = Клип { $number }

# en: ca1c5a79
template-place-sample = Клип { $number } · образец

# en: f216063e
template-place-group =
    { $count ->
        [one] Клип { $number } · заполняет { $count } клип
        [few] Клип { $number } · заполняет { $count } клипа
        [many] Клип { $number } · заполняет { $count } клипов
       *[other] Клип { $number } · заполняет { $count } клипа
    }

# en: 9f1061e6
template-place-group-sample =
    { $count ->
        [one] Клип { $number } · заполняет { $count } клип · образец
        [few] Клип { $number } · заполняет { $count } клипа · образец
        [many] Клип { $number } · заполняет { $count } клипов · образец
       *[other] Клип { $number } · заполняет { $count } клипа · образец
    }

# en: 1cb7d066
template-replace = Заменить…

# en: 02c91864
template-replace-video = Заменить на видео не короче { $seconds } с

# en: 4002a24d
template-replace-photo = Заменить на фото

# en: a8208b5e
template-replace-either = Заменить на фото или видео не короче { $seconds } с

# en: 57abe306
template-replace-sticker = Заменить на стикер или изображение

# en: ca955f7b
template-sticker = Стикер…

# en: 1a1946ab
template-add-after = Добавить после

# en: a258c80e
template-add-after-tip = Добавить ещё один клип после этого

# en: d671598e
template-remove = Убрать

# en: 929e2bb7
template-remove-tip = Убрать этот клип

# en: 1a880f41
template-sound = Звук

# en: 8d8294d7
template-across = По ширине

# en: 78ef0e02
template-down = По высоте

# en: 67c5e21c
template-volume = Громкость

# en: d8691fec
template-volume-whole = Шаблон

# en: fe231e89
template-volume-music = Музыка

# en: 67801307
template-replace-music = Заменить музыку…

# en: 1eb71701
template-text = Текст

# en: 7ad3520b
template-text-number = Текст { $number }
