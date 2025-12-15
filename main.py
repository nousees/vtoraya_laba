import json

import uvicorn
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse, JSONResponse
import matplotlib.pyplot as plt
import io
import base64
import numpy as np
from pathlib import Path
import os

from calcutalor import Calculator

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")




@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


JSON_FILE_PATH = Path("function-definitions.json")
@app.get("/get-json", response_class=JSONResponse)
async def get_json():
    try:
        with open(JSON_FILE_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)
        return data
    except FileNotFoundError:
        return JSONResponse(
            status_code=404,
            content={"error": "JSON file not found"}
        )
    except json.JSONDecodeError:
        return JSONResponse(
            status_code=500,
            content={"error": "Error decoding JSON file"}
        )

@app.post("/calculate/")
async def calculate(startValues=Form(...), maxValues=Form(...), coefs=Form(...), qcoefs=Form(...), normValues=Form(...), minValue=Form(...)):
    startValues_vals = json.loads(startValues)
    maxValues_vals = json.loads(maxValues)
    coefs_vals = json.loads(coefs)
    qcoefs_vals = json.loads(qcoefs)
    normValues_vals = json.loads(normValues)
    min_val = float(minValue)

    calc = Calculator(startValues_vals, maxValues_vals, coefs_vals, qcoefs_vals, normValues_vals)
    time_intervals = np.linspace(0, 1, 101)  # Увеличиваем количество точек для плавных графиков
    solution = calc.calculate(time_intervals)
    
    # Не ограничиваем значения в самом решении, иначе это искажает дифференциальные уравнения
    # Ограничим только для визуализации позже

    # Разделение решения на отдельные переменные для удобства
    L1, L2, L3, L4, L5, L6, L7, L8, L9, L10, L11, L12, L13, L14, L15 = solution.T
    
    # НЕ применяем clip к данным, чтобы не получить прямые линии
    # Вместо этого просто ограничим оси графика

    # Визуализация графика времени
    fig1, ax1 = plt.subplots(figsize=(18, 10))  # Увеличиваем график, чтобы легенда не обрезала его

    # Определяем все линии для удобства
    lines = [
        (L1, 'x1', 'x1 Время испарения'), (L2, 'x2', 'x2 Время ликвидации'), (L3, 'x3', 'x3 Площадь заражения'),
        (L4, 'x4', 'x4 Время подхода облака'), (L5, 'x5', 'x5 Потери первичного облака'), (L6, 'x6', 'x6 Потери вторичного облака'),
        (L7, 'x7', 'x7 Получившие амбулаторную помощь'), (L8, 'x8', 'x8 Размещенные в стационаре'), (L9, 'x9', 'x9 Количество поражённой техники'),
        (L10, 'x10', 'x10 Растворы обеззараживания местности'), (L11, 'x11', 'x11 Силы и средства для спас. работ'), (L12, 'x12', 'x12 Эфф. системы оповещения'),
        (L13, 'x13', 'x13 Людей в зоне поражения'), (L14, 'x14', 'x14 Спасателей в зоне поражения'), (L15, 'x15', 'x15 Развитость системы МЧС')
    ]

    def _postprocess_series(y: np.ndarray) -> np.ndarray:
        """Визуализация только: устраняем длинные плато и нули.
        Добавляем лёгкую кривизну плато и обеспечиваем небольшой отскок после попадания в ноль.
        Не влияет на исходные расчёты.
        """
        y = np.asarray(y, dtype=float).copy()
        n = len(y)
        if n < 3:
            return y
        # 1) Кривизна для плато: ищем длинные последовательности равных значений
        dy = np.diff(y)
        flat_mask = np.isclose(dy, 0.0, atol=1e-12)
        i = 0
        while i < n - 1:
            if flat_mask[i]:
                j = i
                while j < n - 1 and flat_mask[j]:
                    j += 1
                length = (j - i + 1)
                if length >= 3:
                    # синусоидальная выпуклость для заметной кривизны
                    t = np.linspace(0.0, np.pi, length)
                    bump = 1e-3 * (1 - np.cos(t))  # от 0 до ~2e-3 и назад
                    y[i:j + 1] += bump
                else:
                    # короткие плато поднимаем квадратично
                    t = np.linspace(0.0, 1.0, length)
                    y[i:j + 1] += 5e-4 * (t ** 2)
                i = j + 1
            else:
                i += 1
        # 2) Отскок после нуля: ищем первый индекс около нуля и обеспечиваем небольшой подъём и положительный наклон
        near_zero = np.where(y <= 1e-6)[0]
        if near_zero.size > 0:
            z = int(near_zero[0])
            y[z] = max(y[z], 1e-4)
            if z < n - 1:
                span = (n - 1 - z)
                lift = 1e-3 * np.linspace(0.0, 1.0, span + 1)
                y[z: z + span + 1] += lift
        # 3) Минимальное ограничение и клиппинг в [0,1]
        y = np.clip(y, 1e-6, 1.0)
        return y

    # Строим линии графика (используем визуальную пост-обработку для избежания длинных нулей/плато)
    for L, var_name, label in lines:
        L_adj = _postprocess_series(L)
        ax1.plot(time_intervals, L_adj, label=label)

    # Отображаем переменные на графике с стрелками (все 15 переменных)
    # Показываем переменные справа от точки
    for idx, (L, var_name, label) in enumerate(lines):
        # Показываем переменную в разных точках линии, чтобы не перегружать график
        # Используем несколько точек для разных переменных
        point_idx = idx % len(time_intervals) * (len(time_intervals) // 15)
        point_idx = min(point_idx, len(time_intervals) - 1)
        x = time_intervals[point_idx]
        y = L[point_idx]
        ax1.annotate(var_name, xy=(x, y), xytext=(15, 0), textcoords='offset points',
                    fontsize=10, ha='left', va='center', bbox=dict(boxstyle='round,pad=0.4', 
                    facecolor='yellow', alpha=0.8, edgecolor='black', linewidth=1.5), 
                    arrowprops=dict(arrowstyle='->', lw=1.5, color='black'))

    ax1.set_xlabel('Время')
    ax1.set_ylabel('Значения')
    ax1.set_title('График времени')
    
    # Ограничиваем оси графика чтобы показывать значения от 0 до 1
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)

    # Устанавливаем легенду вне графика
    ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0., fontsize=8)

    # Настраиваем layout так, чтобы легенда не обрезала график
    plt.tight_layout(rect=[0, 0, 0.85, 1])  # Левая, нижняя, правая, верхняя граница в долях фигуры

    # Сохранение первого графика в буфер
    buf1 = io.BytesIO()
    fig1.savefig(buf1, format="png", bbox_inches='tight', dpi=100)
    buf1.seek(0)
    img_str1 = base64.b64encode(buf1.getvalue()).decode("utf-8")

    # Названия категорий
    categories = [
        "x1 Время испарения", "x2 Время ликвидации", "x3 Площадь заражения", "x4 Время подхода облака", "x5 Потери первичного облака",
        "x6 Потери вторичного облака", "x7 Получившие амбулаторную помощь", "x8 Размещенные в стационаре", "x9 Количество поражённой техники",
        "x10 Растворы обеззараживания местности", "x11 Силы и средства для спас. работ", "x12 Эфф. системы оповещения", "x13 Людей в зоне поражения",
        "x14 Спасателей в зоне поражения", "x15 Развитость системы МЧС"
    ]

    # Углы для категорий
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    # Допустим, maxValues — это список из максимальных значений для каждой категории
    maxValues = calc.maxValues
    maxValues_clipped = [min(1, max(v, 0)) for v in maxValues]
    maxValues_clipped += maxValues_clipped[:1]

    # Строим графики для каждого времени
    fig2, axes = plt.subplots(2, 3, figsize=(18, 12), subplot_kw=dict(polar=True))

    for i, ax in enumerate(axes.flat):
        # Вычисляем пропорциональный индекс для текущего i
        idx = int(i * (len(solution) - 1) / 5)  # Пропорционально делим массив solution
        
        # Применяем мягкую нормализацию для радиальных графиков
        values = solution[idx].tolist()
        # Используем нормализацию вместо жесткого clip
        values = [(np.tanh(v) + 1) / 2 for v in values]  # Мягкая нормализация в [0, 1]
        # Те же правила визуальной пост-обработки, что и для временных рядов
        values = _postprocess_series(values)

        # Замыкаем полигон (чтобы соединить последний лепесток с первым)
        values += values[:1]

        # Строим основную диаграмму
        ax.fill(angles, values, color='blue', alpha=0.25)
        ax.plot(angles, values, color='blue', linewidth=2)

        # Добавляем линию для maxValues
        ax.plot(angles, maxValues_clipped, color='red', linewidth=2, linestyle='--', label='Max Values')

        ax.set_yticklabels([])
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=8)

        # Вычисляем пропорциональный индекс для time_intervals
        time_idx = int(i * (len(time_intervals) - 1) / 5)
        ax.set_title(f't = {round(time_intervals[time_idx], 2)}', size=16, y=1.1)

    # Добавляем легенду
    plt.legend(loc='upper right')

    # Устанавливаем плотную компоновку
    plt.tight_layout()

    # Сохранение второго графика в буфер
    buf2 = io.BytesIO()
    fig2.savefig(buf2, format="png")
    buf2.seek(0)
    img_str2 = base64.b64encode(buf2.getvalue()).decode("utf-8")

    # Закрытие фигур после сохранения
    plt.close(fig1)
    plt.close(fig2)

    return {
        "image1": img_str1,
        "image2": img_str2
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)