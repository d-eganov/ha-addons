# Denis Home Assistant Add-ons

Репозиторий локальных дополнений для Home Assistant OS.

## Как добавить репозиторий

1. Откройте **Настройки → Дополнения → Магазин дополнений**.
2. Нажмите **⋮** в правом верхнем углу → **Репозитории**.
3. Вставьте URL и нажмите **Добавить**:

```
https://github.com/d-eganov/ha-addons
```

4. Найдите дополнение **Person Filter**, установите его и запустите.

После установки проверьте, что порт `8000/tcp` включён (вкладка **Сеть** дополнения).

## Дополнение Person Filter

Локально на CPU проверяет JPEG-снимки движения с регистратора (`/share/smtp2mqtt/*.jpeg`, обычно 720×576) моделью YOLOv8n ONNX. Возвращает, есть ли человек **вне** зон исключения канала.

Снимки читаются из `/share`. Интернет для инференса не нужен. Модель скачивается один раз при сборке образа.

### Настройки

| Опция | По умолчанию | Смысл |
| --- | --- | --- |
| `confidence` | `0.35` | Порог уверенности детекции человека (0.05–0.95) |
| `iou_threshold` | `0.45` | Порог IoU для NMS |
| `min_box_height_px` | `20` | Отбрасывать слишком низкие рамки (шум, далёкие объекты) |
| `debug_save` | `true` | Сохранять отладочные JPEG с зонами и рамками |
| `debug_dir` | `/share/smtp2mqtt/debug` | Каталог отладочных снимков |
| `debug_keep_last` | `100` | Сколько последних debug-файлов хранить |
| `exclude_zones_json` | `{}` | JSON: канал → список полигонов в процентах кадра `0..100` |

Перед YOLO полигоны канала закрашиваются чёрным. Человек, который целиком попал внутрь зоны исключения, не детектируется. Если зона закрывает только нижнюю часть кадра, человек выше этой полосы по-прежнему может быть найден.

### `exclude_zones_json`

Строка JSON. Ключ — имя канала (`CH1`, `CH2`, …). Значение — список полигонов. Каждый полигон — список точек `[x_pct, y_pct]`, координаты в процентах ширины и высоты кадра.

По умолчанию зоны пустые: `{}`. Синтетический пример — верхняя полоса кадра канала `CH1`:

```json
{"CH1": [[[0,0],[100,0],[100,15],[0,15]]]}
```

Как подобрать зоны:

1. Включите `debug_save`.
2. Дождитесь срабатывания движения или вызовите `/check` вручную.
3. Откройте файл из `/share/smtp2mqtt/debug` — красные зоны и зелёные рамки людей.
4. Поправьте точки в процентах и сохраните настройки дополнения (оно перезапустится).

Некорректный JSON не роняет сервис: в журнале будет ошибка, зоны для проверки не применятся.

Имя канала можно не передавать в `/check`: оно берётся из имени файла, например `12345_CH1_2026-12-21_140000.jpeg` → `CH1`.

### `configuration.yaml`

```yaml
rest_command:
  person_check:
    url: http://127.0.0.1:8000/check
    method: POST
    content_type: application/json
    payload: '{"path": "{{ path }}"}'
    timeout: 20
```

Home Assistant Core на HAOS работает в host network, поэтому `127.0.0.1:8000` доступен, если порт дополнения проброшен на хост.

### `automations.yaml`

Пример для SMTP to MQTT. Если дополнение недоступно, снимок всё равно уходит в Telegram с пометкой `(не проверено)` (fail-open). Если человек не найден — уведомление не отправляется.

Подставьте свой `chat_id`. В примере уведомление отправляется только если дома никого нет, с паузой 30 секунд между срабатываниями.

```yaml
- id: 'camera_motion_person_filter'
  alias: Движение на камерах (регистратор)
  triggers:
    - trigger: mqtt
      topic: smtp2mqtt/camera@example.local
  conditions:
    - condition: template
      value_template: >-
        {{ this.attributes.last_triggered is none or
           (now() - this.attributes.last_triggered).total_seconds() > 30 }}
    - condition: numeric_state
      entity_id: zone.home
      below: 1
  actions:
    - repeat:
        for_each: >-
          {{ trigger.payload_json.mime_parts
             | selectattr('saved_file_name', 'defined')
             | list }}
        sequence:
          - variables:
              snapshot_path: "{{ repeat.item.saved_file_name }}"
              snapshot_name: "{{ snapshot_path.split('/')[-1] }}"
              channel_name: "{{ snapshot_name.split('_')[1] | default('камера') }}"
          - action: rest_command.person_check
            continue_on_error: true
            data:
              path: "{{ snapshot_path }}"
            response_variable: person_check
          - variables:
              checked: >-
                {{ person_check is defined
                   and person_check.status | default(0) | int == 200 }}
              person_found: >-
                {{ checked and person_check.content.person | default(false) }}
          - if:
              - condition: template
                value_template: "{{ (not checked) or person_found }}"
            then:
              - action: telegram_bot.send_photo
                data:
                  chat_id: YOUR_CHAT_ID
                  parse_mode: plain_text
                  file: "{{ snapshot_path }}"
                  caption: >-
                    Движение {{ channel_name }}{% if not checked %} (не проверено){% endif %},
                    {{ now().strftime('%Y-%m-%d %H:%M:%S') }}
    - delay: 30
  mode: single
```

Проверка вручную:

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/check \
  -H 'Content-Type: application/json' \
  -d '{"path":"/share/smtp2mqtt/12345_CH1_2026-12-21_140000.jpeg"}'
```

Подробности и диагностика — в `person-filter/DOCS.md` (вкладка **Документация** дополнения).

Модель YOLOv8n распространяется по лицензии AGPL-3.0 (Ultralytics).
