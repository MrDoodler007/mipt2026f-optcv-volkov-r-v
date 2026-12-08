# ImageRegistration

`vrv-task-generator.md` — карточка задачи по созданию генератора данных.

`generator.py` — marimo-ноутбук генератора данных. На вход принимает rgb картинки из `source_imgs`, генерирует датасет в `gen_data`.

`registration.py` — marimo-ноутбук модуля регистрации изображений, прототип.

`data` — директория ручной разметки точек на сканах Проскудина-Горского.

`scan_rects.png` и `img_rects.png` — временные отладочные файлы, создаваемые `generator.py`.