# Резюме


Задача: исследовать данные по продажам машины и сделать модель предсказаний цены.
Этапы: 
1) EDA и подготовка датасета. 
2) Оценка качества прогноза обычной регрессии, регуляризация L0, L1, L2.
3) Feature engineering и оценка качества.
4) Бизнес метрики.
5) Деплой модели в Streamlit Cloud.

## EDA

Был проведен анализ датасета, выявлены сложные для интепретации данные, требующие декодирования. 
Удалены дубликаты, сделано заполнение медианой.

Наибольшие сложности вызвало декодирование `torque_rpm` признака, который содержал всевозможные варианты заполнения.
Потребовалось применить регулярные выражения и все равно нет уверенности, что данный этап сделан максимально корректно.

После заполнения пропусков медианой, оказалось что тестовые данные содержат дубликаты из тренировочных данных, удалил.

Была сделана оценка данных по разным методам оценки корреляции, методом Пирсона, Спирмена, $\phi_k$.
Очень любопытно, насколько отличаются многие корреляции, та же пара `year - selling_price` давала сильно разные значения.

## LinearRegression

Были исследованы модели линейной регрессии в сочетании с регуляризацией
трех типов $L_1, L_2, L_0$.
Метрика на тесте составила $R^2 \approx 0.621\text{–}0.628$.

Также был использован `ElasticNet`: по результатам подбора гиперпараметров (`alpha = 0.1`, `l1_ratio = 0.0`) итоговая модель совпала с чистой Ridge-регуляризацией ($L_2$).


## OHE

Перед кодированием колонка `name` была разделена на два признака: `brand` и `model`. Само базовое OHE-кодирование дало прирост до $R^2 = 0.7016$, а добавление признака `model` — до $R^2 = 0.7309$.

Был проведен дальнейший `feature engineering` и добавлены несколько нелинейных числовых признаков (`year^2`, `power/V`, `log_power`), что дополнительно улучшило метрику до $R^2 = 0.7498$.

## Бизнес-метрика

Испльзование понятной бизнесу метрики, отклонения цены от истинной не выше чем на 10% дало интересный результат: победила модель без новых числовых признаков.

Бизнес метрика с упором на минимальное количество недопрогнозов показала, что последняя модель справляется лучше всего.

## Результаты

Ниже представлены сравнительные таблицы метрики качества модели $R^2$ и бизнес-метрик `business_metrics` и `new_business_metrics`, первая проверяла на максимальное по модулю расхождение не более чем на 10%, вторая штрафует за недопрогноз и показывает итоговую относительную ошибку.

Для первой бизнес-метрики лучше справилась модель без новых числовых нелинейных признаков,
во втором модель с добавленными числовыми признаками и является итоговым победителем по всем метрикам.
<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>business_metrics</th>
      <th>r2_test</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Ridge + OHE + model (GridSearchCV)</td>
      <td>0.341146</td>
      <td>0.730852</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Ridge + OHE + model + num features (GridSearchCV)</td>
      <td>0.335938</td>
      <td>0.749773</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Ridge + OHE (GridSearchCV)</td>
      <td>0.319010</td>
      <td>0.701571</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ElasticNet (GridSearchCV, scaled)</td>
      <td>0.256510</td>
      <td>0.627952</td>
    </tr>
    <tr>
      <th>4</th>
      <td>L0 (best subset, lambda=1e9, 4 features)</td>
      <td>0.246094</td>
      <td>0.622642</td>
    </tr>
    <tr>
      <th>5</th>
      <td>LinearRegression (unscaled)</td>
      <td>0.239583</td>
      <td>0.621064</td>
    </tr>
    <tr>
      <th>6</th>
      <td>LinearRegression (scaled)</td>
      <td>0.239583</td>
      <td>0.621064</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Lasso (default, scaled)</td>
      <td>0.239583</td>
      <td>0.621065</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Lasso (GridSearchCV, scaled)</td>
      <td>0.236979</td>
      <td>0.625190</td>
    </tr>
  </tbody>
</table>
</div>
<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>new_business_metric</th>
      <th>r2_test</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Ridge + OHE + model + num features (GridSearchCV)</td>
      <td>0.426516</td>
      <td>0.749773</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Ridge + OHE + model (GridSearchCV)</td>
      <td>0.550801</td>
      <td>0.730852</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Ridge + OHE (GridSearchCV)</td>
      <td>0.614578</td>
      <td>0.701571</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ElasticNet (GridSearchCV, scaled)</td>
      <td>0.969338</td>
      <td>0.627952</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Lasso (GridSearchCV, scaled)</td>
      <td>1.030679</td>
      <td>0.625190</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Lasso (default, scaled)</td>
      <td>1.086460</td>
      <td>0.621065</td>
    </tr>
    <tr>
      <th>6</th>
      <td>LinearRegression (scaled)</td>
      <td>1.086466</td>
      <td>0.621064</td>
    </tr>
    <tr>
      <th>7</th>
      <td>LinearRegression (unscaled)</td>
      <td>1.086466</td>
      <td>0.621064</td>
    </tr>
    <tr>
      <th>8</th>
      <td>L0 (best subset, lambda=1e9, 4 features)</td>
      <td>1.090778</td>
      <td>0.622642</td>
    </tr>
  </tbody>
</table>
</div>

В итоге последняя обученная модель `Ridge + OHE + model + num features (GridSearchCV)` была выбрана для инференса.

## Streamlit

Оформил приложение для просмотра весов модели и возможности предсказания цен автомобилей, как вручную, так и по загруженному CSV. Оставлена опция загрузки базового датасета, использованного для обучения модели (при загрузке удаляется target) - режим Default.

- Добавлена возможность добавлять новые данные в общую таблицу при ручном вводе и сохранять итог.
- Веса модели выводятся в порядке значимости, есть слайдер.
- Выводятся графики основных зависимостей для датасета.
- При загрузке пользовательского датасета сделана проверка на валидность набора признаков.
    
Что хотелось бы доработать:
- при ручном вводе есть проблема, что модели не привязаны к бренду; 
- сгруппировать окна ввода для режима Manual, чтобы не занимали много места.
- добавить интерактивные графики.

Для деплоя в облако профайл библоитеки перенесены в необязательные, при необходимости можно установить `uv sync --extra jupyter`
Ссылка на приложение: https://hsemlhw1-39xueu7zjd7d4eb6tbk6bk.streamlit.app/