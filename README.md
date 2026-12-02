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

Были исследованы модель линейной регрессии в сочетанием с регуляризацией
трех типов $L_1, L_2, L_0$.
Метрика $R^2 = 0.62$

Также были использованы ElasticNet, итоговая модель была аналогична обычной Lasso.


## OHE

Перед кодированием колонка `name` была разделена в итоге на два признака: `brand` и `model`. И эт ов итоге дало максимальный прирост метрикми $R^2 = 0.72$.

Был проведен дальнейший `feature engineering` и добавлены несколько нелинейных числовых признаков что дополнительно улучшило метрику $R^2 = 0.74$

## Бизнес-метрика

Испльзование понятной бизнесу метрики, отклонения цены от истинной не выше чем на 10% дало интересный результат: победила модель без новых числовых признаков.

Бизнес метрика с упором на минимальное количество недопрогнозов показала, что последняя модель справляется лучше всего.

## Результаты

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
      <td>0.338542</td>
      <td>0.729622</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Ridge + OHE + model + num features (GridSearchCV)</td>
      <td>0.330729</td>
      <td>0.746811</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Ridge + OHE (GridSearchCV)</td>
      <td>0.311198</td>
      <td>0.705601</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ElasticNet (GridSearchCV, scaled)</td>
      <td>0.252604</td>
      <td>0.635588</td>
    </tr>
    <tr>
      <th>4</th>
      <td>L0 (best subset, lambda=1e9, 4 features)</td>
      <td>0.247396</td>
      <td>0.622795</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Lasso (GridSearchCV, scaled)</td>
      <td>0.243490</td>
      <td>0.625626</td>
    </tr>
    <tr>
      <th>6</th>
      <td>LinearRegression (unscaled)</td>
      <td>0.238281</td>
      <td>0.623150</td>
    </tr>
    <tr>
      <th>7</th>
      <td>LinearRegression (scaled)</td>
      <td>0.238281</td>
      <td>0.623150</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Lasso (default, scaled)</td>
      <td>0.238281</td>
      <td>0.623151</td>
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
      <td>0.433679</td>
      <td>0.747126</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Ridge + OHE + model (GridSearchCV)</td>
      <td>0.558749</td>
      <td>0.729776</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Ridge + OHE (GridSearchCV)</td>
      <td>0.618172</td>
      <td>0.705990</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ElasticNet (GridSearchCV, scaled)</td>
      <td>0.955609</td>
      <td>0.635258</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Lasso (GridSearchCV, scaled)</td>
      <td>1.029737</td>
      <td>0.625196</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Lasso (default, scaled)</td>
      <td>1.084698</td>
      <td>0.622604</td>
    </tr>
    <tr>
      <th>6</th>
      <td>LinearRegression (unscaled)</td>
      <td>1.084704</td>
      <td>0.622604</td>
    </tr>
    <tr>
      <th>7</th>
      <td>LinearRegression (scaled)</td>
      <td>1.084704</td>
      <td>0.622604</td>
    </tr>
    <tr>
      <th>8</th>
      <td>L0 (best subset, lambda=1e9, 4 features)</td>
      <td>1.089679</td>
      <td>0.622297</td>
    </tr>
  </tbody>
</table>
</div>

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