#!/usr/bin/env python3
"""
Входные данные: видеофайл (--video)
Логика: Для одного столика, координаты определяются вручную через cv2.selectROI

Детекция событий для одного столика:
- Стол пустой (EMPTY) — людей в зоне нет
- Стол занят (OCCUPIED) — человек в зоне (пробыл более --min-duration секунд)
- Подход к столу (TEMPORARY) — человек появился, но недостаточно времени для классификации как OCCUPIED

Фиксация трех основных событий:
- GUEST_ARRIVED — человек появился и остался в зоне более --min-duration секунд
- GUEST_LEFT — человек ушел из зоны (отсутствует более 30 секунд)

Аналитика:
- Запись временных меток всех событий в Pandas DataFrame
- Расчет среднего времени между уходом гостя и подходом следующего человека
"""

import argparse
import cv2
import json
import os
import pandas as pd
from ultralytics import YOLO
from datetime import datetime


CONFIG_FILE = 'config.json'


def load_roi():
    """Загрузить ROI из конфига (файл config.json)"""
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'r') as f:
            return json.load(f)
    return None


def save_roi(roi):
    """Сохранить ROI в конфиг (файл config.json)"""
    with open(CONFIG_FILE, 'w') as f:
        json.dump(roi, f)


def select_roi(frame):
    """
    Выделить ROI вручную.
    """
    print("Выделите зону столика мышью и нажмите ENTER или пробел")
    roi = cv2.selectROI('Select Table ROI', frame, fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()
    return roi


def is_table_occupied(boxes, roi):
    """
    Проверить, есть ли люди в зоне ROI.
    Проверяется пересечение bounding box с прямоугольником ROI.
    """
    x, y, w, h = roi
    roi_rect = (x, y, x + w, y + h)

    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        # Проверяем пересечение bounding box с ROI
        if not (x2 < roi_rect[0] or x1 > roi_rect[2] or
                y2 < roi_rect[1] or y1 > roi_rect[3]):
            return True
    return False


def calculate_avg_idle_time(events):
    """
    Рассчитать среднее время между уходом гостя и подходом следующего.
    """
    idle_times = []

    for i in range(len(events) - 1):
        if events[i]['event_type'] == 'GUEST_LEFT' and events[i + 1]['event_type'] == 'GUEST_ARRIVED':
            idle_time = events[i + 1]['timestamp'] - events[i]['timestamp']
            idle_times.append(idle_time)

    if idle_times:
        return sum(idle_times) / len(idle_times)
    return 0


def draw_roi(frame, roi, state):
    """
    Нарисовать ROI на кадре с цветом в зависимости от состояния.
    """
    x, y, w, h = roi

    if state == 'EMPTY':
        color = (0, 255, 0)  # Зеленый - пусто
    elif state == 'TEMPORARY':
        color = (0, 165, 255)  # Оранжевый - временно
    else:
        color = (0, 0, 255)  # Красный - занято

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    # Вывод состояния
    text = f"State: {state}"
    cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return frame


def draw_person_boxes(frame, boxes_with_ids, roi, state, people_tracker):
    """
    Нарисовать bounding boxes для всех людей с категориями.
    """
    rx, ry, rw, rh = roi
    roi_rect = (rx, ry, rx + rw, ry + rh)

    for track_id, (x1, y1, x2, y2) in boxes_with_ids:
        # Проверяем пересечение с ROI
        in_roi = not (x2 < roi_rect[0] or x1 > roi_rect[2] or y2 < roi_rect[1] or y1 > roi_rect[3])

        # Определяем категорию и цвет
        tracker = people_tracker.get(track_id, {'category': 'NEW'})
        category = tracker['category']

        if category == 'SITTING':
            # Сидящий - красный
            color = (0, 0, 255)
            label = f"ID:{track_id} SITTING"
            thickness = 3
        elif category == 'PASSING':
            # Проходящий - желтый
            color = (0, 255, 255)
            label = f"ID:{track_id} PASSING"
            thickness = 2
        else:
            # Новый - белый
            color = (255, 255, 255)
            label = f"ID:{track_id} NEW"
            thickness = 1

        # Если в ROI, подчеркиваем
        if in_roi:
            thickness = max(thickness, 3)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Метка с ID и категорией
        cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        roi_time_frames = len(tracker.get('roi_frames', []))
        if roi_time_frames > 0 and in_roi:
            roi_time_sec = roi_time_frames / 30  # Приблизительно для fps=30
            time_label = f"{roi_time_sec:.1f}s in ROI"
            cv2.putText(frame, time_label, (x1, y2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)

    return frame


def main():
    """
    Основная функция обработки видео.

    Аргументы:
    --video: Путь к видеофайлу (обязательно)
    --reset-roi: Сбросить ROI и выделить заново
    --output: Путь к выходному видео (по умолчанию output.mp4)
    --min-duration: Минимальное время нахождения в ROI для записи события в секундах (по умолчанию 20.0)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, required=True, help='Путь к видеофайлу')
    parser.add_argument('--reset-roi', action='store_true', help='Сбросить ROI и выделить заново')
    parser.add_argument('--output', type=str, default='output.mp4', help='Путь к выходному видео')
    parser.add_argument('--min-duration', type=float, default=20.0, help='Минимальное время нахождения в ROI для записи события (секунды)')
    args = parser.parse_args()

    print(f"Обработка видео: {args.video}")

    # Загрузка видео
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print("Ошибка: не удалось открыть видео")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Разрешение: {width}x{height}, FPS: {fps}, Всего кадров: {total_frames}")

    # Настройка записи видео
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    # Получение или создание ROI
    roi = None
    if args.reset_roi:
        os.remove(CONFIG_FILE)

    roi = load_roi()
    if roi is None:
        # Взять первый кадр для выбора ROI
        ret, frame = cap.read()
        if ret:
            roi = select_roi(frame)
            save_roi(roi)
            print(f"ROI сохранен: {roi}")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Вернуться к началу
        else:
            print("Ошибка: не удалось прочитать кадр для выбора ROI")
            return
    else:
        print(f"ROI загружен: {roi}")

    # Загрузка модели YOLO
    print("Загрузка модели YOLO...")
    model = YOLO('yolov8n.pt')

    # Состояние детекции
    # EMPTY: Никого в ROI
    # TEMPORARY: Кто-то появился, но еще не пробыл --min-duration секунд
    # OCCUPIED: Человек в ROI (пробыл более --min-duration секунд)
    state = 'EMPTY'
    events = []
    current_frame = 0
    occupancy_start_frame = None  # Когда человек появился в ROI
    min_frames = int(args.min_duration * fps)  # Минимальное количество кадров для записи события
    arrival_hysteresis_frames = int(fps * 2.5)  # 2.5 секунды - гистерезис для появления (фильтр ложных срабатываний)
    leave_hysteresis_frames = int(fps * 30.0)  # 30 секунд - гистерезис для ухода (защита от временных пропаданий)
    consecutive_empty = 0  # Счетчик пустых кадров подряд
    consecutive_occupied = 0  # Счетчик занятых кадров подряд

    # Трекинг людей: {track_id: {'roi_frames': [], 'total_roi_time': 0, 'last_seen': frame, 'category': 'NEW'}}
    people_tracker = {}
    # Категории для классификации поведения:
    # NEW - только что обнаружен, еще нет данных о времени в ROI
    # PASSING - был в ROI, но менее --min-duration секунд (проходящий)
    # SITTING - был в ROI более --min-duration секунд (сидящий/гость)

    print(f"Минимальное время нахождения в ROI: {args.min_duration} сек ({min_frames} кадров)")
    print(f"Гистерезис появления: {arrival_hysteresis_frames / fps:.2f} сек")
    print(f"Гистерезис ухода: {leave_hysteresis_frames / fps:.2f} сек (защита от пропаданий)")
    print("Начинаем обработку видео...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Детекция и трекинг людей (класс 0 - person)
        results = model.track(frame, classes=[0], conf=0.5, verbose=False, persist=True)

        # Обновляем информацию о людях и их пребывании в ROI
        current_track_ids = set()
        people_in_roi = []

        if len(results[0].boxes) > 0:
            boxes = results[0].boxes
            for box in boxes:
                track_id = int(box.id) if box.id is not None else None
                if track_id is None:
                    continue

                current_track_ids.add(track_id)
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

                # Проверяем, человек в ROI
                rx, ry, rw, rh = roi
                roi_rect = (rx, ry, rx + rw, ry + rh)
                in_roi = not (x2 < roi_rect[0] or x1 > roi_rect[2] or y2 < roi_rect[1] or y1 > roi_rect[3])

                # Инициализация или обновление трекера
                if track_id not in people_tracker:
                    people_tracker[track_id] = {
                        'roi_frames': [],
                        'total_roi_time': 0,
                        'last_seen': current_frame,
                        'category': 'NEW'
                    }

                # Обновляем данные
                tracker = people_tracker[track_id]
                tracker['last_seen'] = current_frame

                if in_roi:
                    tracker['roi_frames'].append(current_frame)
                    people_in_roi.append((track_id, (x1, y1, x2, y2)))
                else:
                    pass

        # Определяем категорию для каждого человека
        for track_id, tracker in people_tracker.items():
            if len(tracker['roi_frames']) >= min_frames:
                # Человек провел достаточно времени в ROI - сидящий
                tracker['category'] = 'SITTING'
            elif tracker['roi_frames']:
                # Был в ROI, но мало времени - проходящий
                tracker['category'] = 'PASSING'

        # Проверяем занятость столика (есть ли сидящие в ROI)
        sitting_in_roi = any(
            people_tracker[tid]['category'] == 'SITTING'
            for tid, _ in people_in_roi
        )
        raw_occupied = len(people_in_roi) > 0  # Любой человек в ROI

        # Подсчет последовательных кадров для гистерезиса
        if raw_occupied:
            consecutive_occupied += 1
            if state != 'OCCUPIED':
                consecutive_empty = 0  # Сбрасываем только если не в OCCUPIED
        else:
            consecutive_empty += 1
            if state != 'OCCUPIED':
                consecutive_occupied = 0  # Сбрасываем только если не в OCCUPIED

        # Логика состояний (требование задачи: фиксация трех основных событий)
        # 1. Стол пустой (EMPTY) - людей в зоне нет
        # 2. Стол занят (OCCUPIED) - есть человек в зоне
        # 3. Подход к столу (TEMPORARY -> OCCUPIED) - появление человека после периода пустоты
        if state == 'EMPTY':
            # Проверяем появление человека
            if consecutive_occupied >= arrival_hysteresis_frames:
                # Человек появился стабильно - начинаем отслеживать
                state = 'TEMPORARY'
                occupancy_start_frame = current_frame - arrival_hysteresis_frames
                consecutive_occupied = 0
                print(f"[Кадр {current_frame}] Человек появился, переход в TEMPORARY")

        elif state == 'TEMPORARY':
            # Проверяем уход из TEMPORARY (короткое пребывание)
            if consecutive_empty >= arrival_hysteresis_frames:
                duration = (current_frame - occupancy_start_frame) / fps
                print(f"[Кадр {current_frame}] Игнорируем короткое пребывание ({duration:.2f} сек < {args.min_duration} сек)")
                state = 'EMPTY'
                occupancy_start_frame = None
                consecutive_empty = 0
            # Проверяем переход в OCCUPIED по времени И по наличию сидящего в ROI
            elif current_frame - occupancy_start_frame >= min_frames:
                # Есть ли в ROI человек, который уже провел достаточно времени?
                if sitting_in_roi:
                    state = 'OCCUPIED'
                    events.append({
                        'frame': occupancy_start_frame,
                        'timestamp': occupancy_start_frame / fps,
                        'event_type': 'GUEST_ARRIVED',
                        'state': 'OCCUPIED'
                    })
                    print(f"[Кадр {current_frame}] GUEST_ARRIVED (начало на кадре {occupancy_start_frame}, {occupancy_start_frame / fps:.2f} сек)")
            elif current_frame % 50 == 0:
                # Показываем прогресс
                frames_left = min_frames - (current_frame - occupancy_start_frame)
                seconds_left = frames_left / fps
                print(f"[Кадр {current_frame}] TEMPORARY: прошло {(current_frame - occupancy_start_frame) / fps:.1f} сек, осталось {seconds_left:.1f} сек до OCCUPIED")

        elif state == 'OCCUPIED':
            # Проверяем уход из OCCUPIED (более жесткий порог)
            if consecutive_empty >= leave_hysteresis_frames:
                # Человек ушел на более длительное время
                events.append({
                    'frame': current_frame,
                    'timestamp': current_frame / fps,
                    'event_type': 'GUEST_LEFT',
                    'state': 'EMPTY'
                })
                print(f"[Кадр {current_frame}] GUEST_LEFT ({current_frame / fps:.2f} сек)")
                state = 'EMPTY'
                occupancy_start_frame = None
                consecutive_empty = 0

        # Очистка старых track_id (которые не видны > 10 секунд)
        old_threshold = current_frame - int(fps * 10)
        old_ids = [
            tid for tid, tracker in people_tracker.items()
            if tracker['last_seen'] < old_threshold
        ]
        for tid in old_ids:
            del people_tracker[tid]

        # Рисуем ROI с текущим состоянием
        frame = draw_roi(frame, roi, state)

        # Рисуем bounding boxes для людей с категориями
        frame = draw_person_boxes(frame, people_in_roi, roi, state, people_tracker)

        # Записываем кадр
        out.write(frame)

        current_frame += 1

        # Отображение прогресса и состояния (каждые 100 кадров)
        if current_frame % 100 == 0:
            # Считаем людей по категориям
            sitting_count = sum(1 for t in people_tracker.values() if t['category'] == 'SITTING')
            passing_count = sum(1 for t in people_tracker.values() if t['category'] == 'PASSING')
            new_count = sum(1 for t in people_tracker.values() if t['category'] == 'NEW')

            if state == 'OCCUPIED':
                # В OCCUPIED не сбрасываем счетчики, покажем сколько человек был и сколько отсутствует
                absence_time = consecutive_empty / fps
                print(f"[Кадр {current_frame}] Состояние: {state}, Отсутствует {absence_time:.1f} сек (порог {leave_hysteresis_frames / fps:.1f} сек)")
            else:
                print(f"[Кадр {current_frame}] Состояние: {state}, Occupied: {consecutive_occupied}, Empty: {consecutive_empty}, Люди: SITTING={sitting_count}, PASSING={passing_count}, NEW={new_count}")

    # Освобождение ресурсов
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print("\n=== Аналитика ===")

    if not events:
        print("Событий не обнаружено")
        return

    # Сохранение событий в CSV 
    df = pd.DataFrame(events)
    report_file = 'analytics_report.csv'
    df.to_csv(report_file, index=False)
    print(f"Отчет сохранен: {report_file}")

    # Вывод базовой статистики 
    print(f"\nВсего событий: {len(events)}")

    arrivals = [e for e in events if e['event_type'] == 'GUEST_ARRIVED']
    departures = [e for e in events if e['event_type'] == 'GUEST_LEFT']

    print(f"Подходов к столу: {len(arrivals)}")
    print(f"Уходов от стола: {len(departures)}")

    # Расчет среднего времени между уходом гостя и подходом следующего 
    avg_idle = calculate_avg_idle_time(events)
    print(f"Среднее время между уходом и подходом: {avg_idle:.2f} сек")

    print(f"\nВидео с визуализацией сохранено: {args.output}")


if __name__ == '__main__':
    main()











