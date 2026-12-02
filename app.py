import pickle, streamlit as st

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import seaborn as sns


random.seed(42)
np.random.seed(42)

uploaded = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"

st.title("ML Model Dashboard for cars dataset", icon=":material/dashboard:")

@st.cache_resource
def load_model():
    return pickle.load(open("model.pkl", "rb"))

@st.cache_data
def default_df(uploaded):
    
    if uploaded is None:
        st.stop()
    return pd.read_csv(uploaded)



artifact=load_model()
ohe=artifact['ohe']
medians=artifact['medians']
year_mean=artifact['year_mean']
best_model=artifact['best_model']

cols=['name', 'year', 'km_driven', 'fuel', 'seller_type',
       'transmission', 'owner', 'mileage', 'engine', 'max_power', 'seats',
       'torque']


def csv_preprocess(df_user):
    df_user = df_user.copy()

    if not pd.api.types.is_numeric_dtype(df_user['engine']):
        engine = df_user['engine'].astype(str).str.extract(r'([0-9]+(?:\.[0-9]+)?)\s*(.*)')
        df_user['engine'] = engine[0].astype(float)

    if not pd.api.types.is_numeric_dtype(df_user['max_power']):
        mp = df_user['max_power'].astype(str).str.extract(r'([0-9]+(?:\.[0-9]+)?)\s*(.*)')
        df_user['max_power'] = mp[0].astype(float)

    if not pd.api.types.is_numeric_dtype(df_user['mileage']):
        mileage = df_user['mileage'].astype(str).str.extract(r'([0-9]+(?:\.[0-9]+)?)\s*(.*)')
        fuel = df_user['fuel']
        unit = mileage[1]

        df_user['mileage'] = mileage[0].astype(float)

        conds = [
            (fuel == 'CNG') & (unit == 'km/kg'),
            (fuel == 'LPG') & (unit == 'km/kg'),
        ]
        choices = [
            df_user['mileage'] * 0.175,
            df_user['mileage'] * 0.54,
        ]
        df_user['mileage'] = np.select(conds, choices, df_user['mileage'])

    if not pd.api.types.is_numeric_dtype(df_user['torque']) or 'max_torque_rpm' not in df_user.columns:
        # Уберем регистр и запятую:
        torque_str = df_user['torque'].where(df_user['torque'].notna(), np.nan)
        torque_str = torque_str.astype(str).where(df_user['torque'].notna(), np.nan)
        torque_str = torque_str.str.replace(',', '', regex=False).str.lower()

        # Извлечем данные сначала по базовому шаблону для Nm
        nm_rpm = torque_str.str.extract(r'([0-9]+(?:\.[0-9]+)?)\s*(nm)@?\s*.*?-?([0-9]+)\s*(rpm)')

        # Теперь для kgm
        kgm = torque_str.str.extract(r'([0-9]+(?:\.[0-9]+)?)\s*(kgm)@?\s*.*?-?([0-9]+)\s*(rpm)')
        mask_kgm = kgm[1] == 'kgm'

        df_user['torque_new'] = nm_rpm[0].astype(float)
        df_user['max_torque_rpm'] = nm_rpm[2].astype(float)
        df_user.loc[mask_kgm, 'torque_new'] = kgm[0].astype(float) * 9.81
        df_user.loc[mask_kgm, 'max_torque_rpm'] = kgm[2].astype(float)

        # Теперь вариант где размерности в скобках
        nm_rpm_pr = torque_str.str.extract(r'([0-9]+(?:\.[0-9]+)?)\s*@?(?:at)?\s*.*?-?([0-9]+)\s*(\([a-zA-Z]+.*?\s*[a-zA-Z]+\))')

        mask_kgm_pr = nm_rpm_pr[2] == '(kgm@ rpm)'
        mask_nm_pr = nm_rpm_pr[2] == '(nm@ rpm)'

        df_user.loc[mask_kgm_pr, 'torque_new'] = nm_rpm_pr[0].astype(float) * 9.81
        df_user.loc[mask_kgm_pr, 'max_torque_rpm'] = nm_rpm_pr[1].astype(float)
        df_user.loc[mask_nm_pr, 'torque_new'] = nm_rpm_pr[0].astype(float)
        df_user.loc[mask_nm_pr, 'max_torque_rpm'] = nm_rpm_pr[1].astype(float)

        # Посмотрим, что еще осталось вытащить
        torque_left_mask = df_user['max_torque_rpm'].isna() & torque_str.notna()

        nm_rpm_left = torque_str.str.extract(r'([0-9]+(?:\.[0-9]+)?).*?\s+-?([0-9]+(?:\.[0-9]+)?).*?$')
        df_user.loc[torque_left_mask, 'torque_new'] = nm_rpm_left[0].astype(float)
        df_user.loc[torque_left_mask, 'max_torque_rpm'] = nm_rpm_left[1].astype(float)

        # 48@ 3000+/-500(nm@ rpm), 51nm@ 4000+/-500rpm
        pm_pattern = r'(\d+(?:\.\d+)?)\s*(?:nm)?@\s*(\d+)\+/-(\d+)'
        nm_rpm_plus_minus = torque_str.str.extract(pm_pattern)
        mask_pm = nm_rpm_plus_minus.notna().all(axis=1)
        df_user.loc[mask_pm, 'torque_new'] = nm_rpm_plus_minus.loc[mask_pm, 0].astype(float)
        df_user.loc[mask_pm, 'max_torque_rpm'] = nm_rpm_plus_minus.loc[mask_pm, 1].astype(float) + nm_rpm_plus_minus.loc[mask_pm, 2].astype(float)

        # 400nm
        torque_last_mask = df_user['max_torque_rpm'].isna() & torque_str.notna()
        nm_rpm_one_last = torque_str.str.extract(r'(^[0-9]+(?:\.[0-9]+)?)\s*?[aA-zZ]*?\s*?$')
        df_user.loc[torque_last_mask, 'torque_new'] = nm_rpm_one_last[0].astype(float)

        df_user.drop('torque', axis=1, inplace=True)
        df_user.rename(columns={'torque_new': 'torque'}, inplace=True)

    df_user.fillna(medians, inplace=True)

    df_user['seats'] = df_user['seats'].astype(int)

    name_clean = df_user['name'].fillna('Unknown').astype(str)
    name_str = name_clean.str.split()

    if (name_str.str.len() > 1).any():
        df_user['name'] = name_str.str[0]
        df_user['model'] = name_str.str[1].fillna('Unknown')
    elif 'model' not in df_user.columns:
        df_user['name'] = name_str.str[0]
        df_user['model'] = 'Unknown'

    return df_user

def encoder(df_user):
    cat_cols = list(ohe.feature_names_in_)

    for col,cat in zip(cat_cols,ohe.categories_):
        if cat.dtype==object:
            df_user[col]=df_user[col].astype(str)

    num_cols_cat = [col for col in df_user.columns if col not in cat_cols]

    X_train_ohe_new_arr = ohe.transform(df_user[cat_cols])

    ohe_cols = ohe.get_feature_names_out(cat_cols)
    X_train_new_ohe = pd.concat([df_user[num_cols_cat], pd.DataFrame(X_train_ohe_new_arr, columns=ohe_cols, index=df_user.index)],axis=1)
    X_train_ohe_featured=X_train_new_ohe.copy()
    X_train_ohe_featured['year^2']=(X_train_ohe_featured['year']-year_mean)**2 # Центрируем, чтобы выделить именно компоненту кривизны
    engine_safe = X_train_ohe_featured['engine'].replace(0, medians['engine'])
    X_train_ohe_featured['power/V']=X_train_ohe_featured['max_power']/engine_safe
    X_train_ohe_featured['log_power']=np.log(X_train_ohe_featured['max_power']+1)
    X_train_ohe_featured = X_train_ohe_featured[best_model.feature_names_in_]

    return X_train_ohe_featured, cat_cols, num_cols_cat

def check(df):
    if df is None or df.empty:
        return False
    for col in cols:
        if col not in df.columns or df[col].isna().all():
            return False
    return True

def visual(df):

    fig,axes=plt.subplots(nrows=2,ncols=2,figsize=(15,8))
    sns.histplot(df,x='mileage',hue='fuel',ax=axes[0,0])
    sns.scatterplot(df,x='max_power',y='sell_price',hue='transmission',ax=axes[0,1])
    sns.scatterplot(df,x='max_power',y='sell_price',hue='owner',ax=axes[1,0])
    sns.histplot(df,x='year',y='sell_price',ax=axes[1,1])
    st.pyplot(fig)
    plt.close(fig)

def vis_weight(top_n=20):
    coefs = best_model.named_steps["model"].coef_
    ws = pd.Series(coefs, index=best_model.feature_names_in_)
    top_ws = ws.reindex(ws.abs().sort_values(ascending=False).index[:top_n]).sort_values()

    fig_height = max(4.0, top_n * 0.28)
    fig, ax = plt.subplots(figsize=(7, fig_height))
    colors = ["crimson" if v < 0 else "steelblue" for v in top_ws]
    ax.barh(top_ws.index, top_ws.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    with st.container(height=450):
        st.pyplot(fig)
    plt.close(fig)

with st.expander("Model weights"):
    top_n=st.slider('Number of feature weights',min_value=5,max_value=len(best_model.feature_names_in_),value=15,step=1)
    vis_weight(top_n)

mode=st.radio("Mode",["CSV","Manual", "Default"])

if mode=='Manual':
    cat_options = dict(zip(ohe.feature_names_in_, ohe.categories_))
    brand=st.selectbox('Brand',cat_options['name'])
    owner=st.selectbox('Owner',cat_options['owner'])
    seller=st.selectbox('Seller',cat_options['seller_type'])
    model=st.selectbox('Model',cat_options['model'])
    seats=st.selectbox('Seats',cat_options['seats'])
    fuel = st.selectbox("Fuel", cat_options["fuel"])
    transmission = st.selectbox("Transmission", cat_options["transmission"])
    year=st.number_input('Year', min_value=1990, max_value=2026, value=2017,step=1)
    engine=st.number_input('Engine, cc', min_value=1.0, value=1200.0)
    max_power=st.number_input('Max power', min_value=0.0, value=80.0, step=10.0)
    mileage=st.number_input('Mileage', min_value=0.0, value=19.0, step=1.0)
    torque=st.number_input('Torque, Nm', min_value=5, value=50, step=1)
    max_rpm=st.number_input('Max RPM', min_value=500, value=4000,step=100)
    km=st.number_input('Km driven', min_value=0,value=50000,step=1000)

    df_manual = pd.DataFrame([{
    'name': brand,
    'model':model,
    'year': year,
    'km_driven': km,
    'fuel': fuel,
    'seller_type': seller,
    'transmission': transmission,
    'owner': owner,
    'mileage': mileage,
    'engine': engine,
    'max_power': max_power,
    'seats': seats,
    'torque': torque,
    'max_torque_rpm': max_rpm,
    }])

    df_encoded, cats, nums = encoder(df_manual)
    preds = best_model.predict(df_encoded)
    df_manual['sell_price'] = preds
    
    

    if "rows" not in st.session_state:
        st.session_state.rows =[]
        

    if st.button("+"):
        st.session_state.rows.append(df_manual.iloc[0].to_dict())
        
    
    if st.session_state.rows:
        table_res=pd.DataFrame(st.session_state.rows)
        table_bts=table_res.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV",data=table_bts,file_name="data.csv", mime="text/csv")
        st.dataframe(table_res)
    else:
        st.dataframe(df_manual)

        
    

elif mode=='Default':

    df_user = default_df(uploaded).drop('selling_price',axis=1)

    df_user=csv_preprocess(df_user)

    df_encoded,cats,nums=encoder(df_user)
    preds=best_model.predict(df_encoded)

    df_user['sell_price']=preds
    st.dataframe(df_user)

    visual(df_user)

else:
    file=st.file_uploader('Pick a CSV', type=['csv'])

    if file is not None:

        uploaded=file
    else:
        st.stop()

    

    df_user = default_df(uploaded).drop(['selling_price','sell_price'],axis=1,errors='ignore')

    if check(df_user):

        df_user=csv_preprocess(df_user)
    else:
        st.warning("User dataset is not correct")
        st.stop()
    
    df_encoded,cats,nums=encoder(df_user)
    preds=best_model.predict(df_encoded)

    df_user['sell_price']=preds
    st.dataframe(df_user)
    visual(df_user)

