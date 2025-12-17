import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime
import joblib
import os

# Configuración de la página
st.set_page_config(
    page_title="Forecasting de Ventas 2025",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados
st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    .stMetric {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stMetric label {
        color: #666 !important;
        font-weight: 600 !important;
    }
    .stMetric [data-testid="stMetricValue"] {
        color: #1f1f1f !important;
        font-size: 1.8rem !important;
        font-weight: 700 !important;
    }
    .stMetric [data-testid="stMetricDelta"] {
        color: #667eea !important;
    }
    h1 {
        color: #667eea;
        font-weight: 700;
    }
    h2 {
        color: #764ba2;
        font-weight: 600;
    }
    h3 {
        color: #667eea;
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    div[data-testid="stDataFrame"] {
        background-color: white;
        border-radius: 10px;
        padding: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# Función para cargar datos
@st.cache_data
def cargar_datos():
    try:
        # Obtener ruta base del proyecto
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_path = os.path.join(base_path, 'data', 'processed', 'inferencia_df_transformado.csv')
        
        if not os.path.exists(data_path):
            st.error(f"❌ No se encontró el archivo en: {data_path}")
            st.stop()
        
        df = pd.read_csv(data_path)
        df['fecha'] = pd.to_datetime(df['fecha'])
        return df
    except Exception as e:
        st.error(f"❌ Error al cargar datos: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        st.stop()

# Función para cargar modelo
@st.cache_resource
def cargar_modelo():
    try:
        # Obtener ruta base del proyecto
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_path, 'models', 'modelo_final.joblib')
        
        if not os.path.exists(model_path):
            st.error(f"❌ No se encontró el modelo en: {model_path}")
            st.stop()
        
        modelo = joblib.load(model_path)
        return modelo
    except Exception as e:
        st.error(f"❌ Error al cargar modelo: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        st.stop()

# Función para realizar predicciones recursivas
def predecir_recursivo(df_producto, modelo, escenario_competencia, ajuste_descuento):
    """
    Realiza predicciones recursivas día por día, actualizando los lags después de cada predicción.
    """
    df_pred = df_producto.copy()
    df_pred = df_pred.sort_values('fecha').reset_index(drop=True)
    
    # Ajustar descuento y recalcular variables derivadas
    df_pred['precio_venta'] = df_pred['precio_base'] * (1 + ajuste_descuento / 100)
    
    # Ajustar precio de competencia según escenario (directamente)
    factor_comp = 1 + escenario_competencia / 100
    df_pred['precio_competencia'] = df_pred['precio_competencia'] * factor_comp
    
    # Recalcular variables derivadas
    df_pred['descuento_porcentaje'] = ((df_pred['precio_venta'] - df_pred['precio_base']) / df_pred['precio_base']) * 100
    df_pred['ratio_precio'] = df_pred['precio_venta'] / df_pred['precio_competencia']
    df_pred['diff_precio'] = df_pred['precio_venta'] - df_pred['precio_competencia']
    
    # Array para almacenar predicciones
    predicciones = []
    
    # Predecir día por día
    for i in range(len(df_pred)):
        # Preparar datos para predicción
        fila = df_pred.iloc[i:i+1].copy()
        
        # Verificar que todas las columnas del modelo existan
        columnas_modelo = modelo.feature_names_in_
        columnas_faltantes = [col for col in columnas_modelo if col not in fila.columns]
        
        if columnas_faltantes:
            # Solo mostrar una vez al inicio
            if i == 0:
                st.warning(f"⚠️ Añadiendo {len(columnas_faltantes)} columnas faltantes con valor 0")
                st.write(f"Primeras columnas faltantes: {columnas_faltantes[:10]}")
            # Añadir columnas faltantes con valor 0
            for col in columnas_faltantes:
                fila[col] = 0
        
        # Ordenar columnas según el modelo
        X = fila[columnas_modelo]
        
        # Realizar predicción
        try:
            prediccion = modelo.predict(X)[0]
            prediccion = max(0, prediccion)  # No permitir ventas negativas
            predicciones.append(prediccion)
        except Exception as e:
            st.error(f"❌ Error en predicción día {i+1}: {e}")
            predicciones.append(0)
        
        # Actualizar lags para el siguiente día (si no es el último día)
        if i < len(df_pred) - 1:
            # Desplazar lags hacia adelante (nombres sin guiones bajos: lag1, lag2, etc.)
            for lag in range(7, 1, -1):
                col_actual = f'lag{lag}'
                col_anterior = f'lag{lag-1}'
                if col_actual in df_pred.columns and col_anterior in df_pred.columns:
                    df_pred.loc[i+1, col_actual] = df_pred.loc[i, col_anterior]
            
            # Actualizar lag1 con la predicción actual
            if 'lag1' in df_pred.columns:
                df_pred.loc[i+1, 'lag1'] = prediccion
            
            # Actualizar media móvil de 7 días
            if 'media_movil_7d' in df_pred.columns:
                # Tomar las últimas 7 predicciones (o las disponibles si son menos)
                ventana = predicciones[-7:] if len(predicciones) >= 7 else predicciones
                df_pred.loc[i+1, 'media_movil_7d'] = np.mean(ventana)
    
    # Añadir predicciones al dataframe
    df_pred['unidades_predichas'] = predicciones
    df_pred['ingresos_predichos'] = df_pred['unidades_predichas'] * df_pred['precio_venta']
    
    return df_pred

# Cargar datos y modelo
df_original = cargar_datos()
modelo = cargar_modelo()

# Función para extraer nombre real del producto desde one-hot encoding
def extraer_nombre_producto(row):
    """Extrae el nombre del producto desde las columnas one-hot nombre_h_*"""
    cols_nombre = [col for col in row.index if col.startswith('nombre_h_')]
    for col in cols_nombre:
        if row[col] == 1:
            return col.replace('nombre_h_', '')
    return row['producto_id']  # Fallback al ID si no encuentra el nombre

# Añadir columna con nombre real del producto
df_original['nombre_producto'] = df_original.apply(extraer_nombre_producto, axis=1)

# SIDEBAR - Controles de simulación
st.sidebar.markdown("## 🎯 Controles de Simulación")

# Obtener lista de productos únicos
productos = sorted(df_original['nombre_producto'].unique())

# Selector de producto
producto_seleccionado = st.sidebar.selectbox(
    "📦 Selecciona un producto:",
    productos,
    index=0
)

# Slider de descuento
ajuste_descuento = st.sidebar.slider(
    "💰 Ajuste de descuento:",
    min_value=-50,
    max_value=50,
    value=0,
    step=5,
    format="%d%%",
    help="Ajusta el descuento sobre el precio base"
)

# Selector de escenario de competencia
st.sidebar.markdown("### 🏪 Escenario de competencia")
escenario_comp = st.sidebar.radio(
    "Selecciona el escenario:",
    ["Actual (0%)", "Competencia -5%", "Competencia +5%"],
    index=0,
    help="Simula cambios en los precios de la competencia"
)

# Mapear escenario a porcentaje
escenarios_map = {
    "Actual (0%)": 0,
    "Competencia -5%": -5,
    "Competencia +5%": 5
}
escenario_porcentaje = escenarios_map[escenario_comp]

# Botón de simulación
simular = st.sidebar.button("🚀 Simular Ventas", type="primary", use_container_width=True)

# Información adicional
st.sidebar.markdown("---")
st.sidebar.markdown("### ℹ️ Información")
st.sidebar.info(f"""
**Producto:** {producto_seleccionado}

**Ajustes:**
- Descuento: {ajuste_descuento:+d}%
- Competencia: {escenario_porcentaje:+d}%

**Período:** Noviembre 2025
""")

# ZONA PRINCIPAL
if simular:
    with st.spinner("🔄 Ejecutando simulación recursiva..."):
        # Filtrar datos del producto seleccionado
        df_producto = df_original[df_original['nombre_producto'] == producto_seleccionado].copy()
        
        if df_producto.empty:
            st.error(f"❌ No hay datos para el producto {producto_seleccionado}")
            st.stop()
        
        # Realizar predicción recursiva
        df_resultado = predecir_recursivo(df_producto, modelo, escenario_porcentaje, ajuste_descuento)
        
        # Debug: Verificar que hay predicciones
        if 'unidades_predichas' not in df_resultado.columns:
            st.error("❌ Error: No se generaron predicciones")
            st.stop()
        
        # Verificar si hay valores nulos
        if df_resultado['unidades_predichas'].isna().all():
            st.error("❌ Error: Todas las predicciones son nulas")
            st.write("Columnas disponibles:", df_resultado.columns.tolist())
            st.stop()
        
        # Calcular métricas
        unidades_totales = df_resultado['unidades_predichas'].sum()
        ingresos_totales = df_resultado['ingresos_predichos'].sum()
        precio_promedio = df_resultado['precio_venta'].mean()
        descuento_promedio = df_resultado['descuento_porcentaje'].mean()
        
        # HEADER
        st.markdown(f"# 📈 Dashboard de Predicción - Noviembre 2025")
        st.markdown(f"### 📦 Producto: **{producto_seleccionado}**")
        st.markdown("---")
        
        # KPIs DESTACADOS
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="📊 Unidades Totales",
                value=f"{int(unidades_totales):,}",
                delta=None
            )
        
        with col2:
            st.metric(
                label="💰 Ingresos Proyectados",
                value=f"{ingresos_totales:,.2f} €",
                delta=None
            )
        
        with col3:
            st.metric(
                label="💵 Precio Promedio",
                value=f"{precio_promedio:.2f} €",
                delta=f"{ajuste_descuento:+d}%"
            )
        
        with col4:
            st.metric(
                label="🎁 Descuento Promedio",
                value=f"{descuento_promedio:.1f}%",
                delta=None
            )
        
        st.markdown("---")
        
        # GRÁFICO DE PREDICCIÓN DIARIA
        st.markdown("## 📉 Predicción Diaria de Ventas")
        
        fig, ax = plt.subplots(figsize=(14, 6))
        sns.set_style("whitegrid")
        
        # Crear gráfico de línea
        dias = df_resultado['fecha'].dt.day
        ventas = df_resultado['unidades_predichas']
        
        ax.plot(dias, ventas, marker='o', linewidth=2.5, markersize=6, 
                color='#667eea', label='Unidades Predichas')
        
        # Marcar Black Friday (día 28)
        black_friday_idx = df_resultado[df_resultado['fecha'].dt.day == 28].index
        if len(black_friday_idx) > 0:
            bf_idx = black_friday_idx[0]
            bf_dia = df_resultado.loc[bf_idx, 'fecha'].day
            bf_ventas = df_resultado.loc[bf_idx, 'unidades_predichas']
            
            ax.axvline(x=bf_dia, color='red', linestyle='--', linewidth=2, alpha=0.7)
            ax.plot(bf_dia, bf_ventas, 'ro', markersize=12, markeredgewidth=2, 
                   markeredgecolor='darkred', label='Black Friday')
            ax.annotate('🛍️ Black Friday', 
                       xy=(bf_dia, bf_ventas), 
                       xytext=(bf_dia-2, bf_ventas + max(ventas)*0.1),
                       fontsize=12, fontweight='bold', color='red',
                       arrowprops=dict(arrowstyle='->', color='red', lw=2))
        
        ax.set_xlabel('Día de Noviembre', fontsize=12, fontweight='bold')
        ax.set_ylabel('Unidades Vendidas', fontsize=12, fontweight='bold')
        ax.set_title('Predicción de Ventas Diarias - Noviembre 2025', 
                    fontsize=14, fontweight='bold', color='#764ba2')
        ax.legend(fontsize=10, loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Configurar eje X para mostrar todos los días
        ax.set_xticks(range(1, 31, 2))
        ax.set_xlim(0.5, 30.5)
        
        plt.tight_layout()
        st.pyplot(fig)
        
        st.markdown("---")
        
        # TABLA DETALLADA
        st.markdown("## 📋 Detalle Diario de Predicciones")
        
        # Preparar tabla para visualización
        tabla_display = df_resultado[['fecha', 'precio_venta', 'precio_competencia', 
                                       'descuento_porcentaje', 'unidades_predichas', 
                                       'ingresos_predichos']].copy()
        
        # Añadir día de la semana
        tabla_display['dia_semana'] = tabla_display['fecha'].dt.day_name()
        
        # Reordenar columnas
        tabla_display = tabla_display[['fecha', 'dia_semana', 'precio_venta', 
                                        'precio_competencia', 'descuento_porcentaje',
                                        'unidades_predichas', 'ingresos_predichos']]
        
        # Renombrar columnas
        tabla_display.columns = ['Fecha', 'Día', 'Precio Venta (€)', 'Precio Comp. (€)', 
                                 'Descuento (%)', 'Unidades', 'Ingresos (€)']
        
        # Formatear columnas
        tabla_display['Precio Venta (€)'] = tabla_display['Precio Venta (€)'].apply(lambda x: f"{x:.2f}")
        tabla_display['Precio Comp. (€)'] = tabla_display['Precio Comp. (€)'].apply(lambda x: f"{x:.2f}")
        tabla_display['Descuento (%)'] = tabla_display['Descuento (%)'].apply(lambda x: f"{x:.1f}")
        tabla_display['Unidades'] = tabla_display['Unidades'].apply(lambda x: f"{int(x):,}")
        tabla_display['Ingresos (€)'] = tabla_display['Ingresos (€)'].apply(lambda x: f"{x:,.2f}")
        
        # Añadir emoji al Black Friday
        tabla_display['Fecha'] = tabla_display['Fecha'].apply(
            lambda x: f"🛍️ {x}" if pd.to_datetime(x).day == 28 else str(x)
        )
        
        # Mostrar tabla
        st.dataframe(tabla_display, width='stretch', height=400)
        
        st.markdown("---")
        
        # COMPARATIVA DE ESCENARIOS
        st.markdown("## 🔄 Comparativa de Escenarios de Competencia")
        st.markdown("*Manteniendo el ajuste de descuento actual*")
        
        col1, col2, col3 = st.columns(3)
        
        escenarios_comparar = [0, -5, 5]
        nombres_escenarios = ["Actual (0%)", "Competencia -5%", "Competencia +5%"]
        
        with st.spinner("Calculando escenarios..."):
            for i, (escenario, nombre) in enumerate(zip(escenarios_comparar, nombres_escenarios)):
                df_escenario = predecir_recursivo(df_producto, modelo, escenario, ajuste_descuento)
                unidades_esc = df_escenario['unidades_predichas'].sum()
                ingresos_esc = df_escenario['ingresos_predichos'].sum()
                
                with [col1, col2, col3][i]:
                    st.markdown(f"### {nombre}")
                    st.metric(
                        label="📊 Unidades",
                        value=f"{int(unidades_esc):,}",
                        delta=f"{int(unidades_esc - unidades_totales):+,}" if escenario != escenario_porcentaje else None
                    )
                    st.metric(
                        label="💰 Ingresos",
                        value=f"{ingresos_esc:,.0f} €",
                        delta=f"{ingresos_esc - ingresos_totales:+,.0f} €" if escenario != escenario_porcentaje else None
                    )
        
        st.markdown("---")
        st.success("✅ Simulación completada con éxito")
        
else:
    # Pantalla inicial
    st.markdown("# 📈 Sistema de Forecasting de Ventas 2025")
    st.markdown("---")
    
    st.markdown("""
    ## 👋 Bienvenido al Dashboard de Predicción
    
    Esta aplicación te permite **simular y visualizar predicciones de ventas** para noviembre de 2025
    utilizando un modelo de Machine Learning entrenado.
    
    ### 🚀 Cómo usar la aplicación:
    
    1. **Selecciona un producto** en el panel lateral
    2. **Ajusta el descuento** que deseas aplicar (-50% a +50%)
    3. **Elige un escenario de competencia** (precios de la competencia)
    4. **Pulsa "Simular Ventas"** para ver las predicciones
    
    ### 📊 Qué verás en los resultados:
    
    - 📈 **KPIs principales**: Unidades totales, ingresos proyectados, precio y descuento promedio
    - 📉 **Gráfico de ventas diarias**: Visualización de las predicciones con Black Friday destacado
    - 📋 **Tabla detallada**: Predicciones día por día con todos los detalles
    - 🔄 **Comparativa de escenarios**: Impacto de diferentes precios de competencia
    
    ### 🎯 Características destacadas:
    
    - ✅ Predicciones **recursivas día por día** con actualización de lags
    - ✅ Black Friday (28 nov) destacado visualmente
    - ✅ Comparación automática de escenarios
    - ✅ Interfaz moderna y fácil de usar
    
    ---
    
    👈 **Comienza seleccionando un producto en el panel lateral**
    """)
    
    # Mostrar información del dataset
    st.markdown("### 📦 Información del Dataset")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info(f"""
        **Productos disponibles:**
        {len(df_original['nombre'].unique())}
        """)
    
    with col2:
        st.info(f"""
        **Período de predicción:**
        Noviembre 2025 (30 días)
        """)
    
    with col3:
        st.info(f"""
        **Registros totales:**
        {len(df_original):,}
        """)
    
    # Mostrar ejemplo de productos
    st.markdown("### 🛍️ Muestra de Productos Disponibles")
    productos_muestra = df_original[['nombre_producto', 'categoria', 'subcategoria', 'precio_base']].drop_duplicates().head(10)
    productos_muestra = productos_muestra.rename(columns={
        'nombre_producto': 'Producto',
        'categoria': 'Categoría',
        'subcategoria': 'Subcategoría',
        'precio_base': 'Precio Base (€)'
    })
    st.dataframe(productos_muestra, width='stretch')