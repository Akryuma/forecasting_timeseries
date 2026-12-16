from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

def evaluate_model(model: LinearRegression | Ridge, y_test: np.ndarray, y_pred: np.ndarray, y_test_real: np.ndarray, y_pred_real: np.ndarray, model_name="Model"):
    """Evaluates the model's performance:
    - Log variance evaluation:
        - MSE
        - MAE
        - R2
    - Real and Log variance evaluation:
        - R2
    - Generates plots comparing true and predicted values."""
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2_log = r2_score(y_test, y_pred)
    r2_real = r2_score(y_test_real, y_pred_real)

    print(f"---------- {model_name} ----------")
    if hasattr(model, "coef_"):
        print("Coeffs:", model.coef_)
    if hasattr(model, "intercept_"):
        print("Intercept:", model.intercept_)
    print("")
    print("Log variance evaluation:")
    print(f"MSE: {mse}, MAE: {mae}")
    print(f"R2 (log variance): {r2_log}")
    print("")
    print("Real variance evaluation:")
    print(f"R2 (real variance): {r2_real}")

    plotly_df = pd.DataFrame({
        "Index": np.arange(len(y_test)),
        "True values": y_test,
        "Predicted": y_pred
    })

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=plotly_df["Index"], y=plotly_df["True values"], mode='lines', name='True values'))
    fig.add_trace(go.Scatter(x=plotly_df["Index"], y=plotly_df["Predicted"], mode='lines', name='Predicted'))
    fig.update_xaxes(title_text="Time Index")
    fig.update_yaxes(title_text="Variance (log variance)")
    fig.update_layout(title=f"{model_name} - True vs Predicted values over Time (log variance)")
    fig.show()
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=plotly_df["True values"], y=plotly_df["Predicted"], mode='markers', name='True values vs. Predicted'))
    fig.add_trace(go.Scatter(x=[plotly_df["True values"].min(), plotly_df["True values"].max()],
                             y=[plotly_df["True values"].min(), plotly_df["True values"].max()],
                             mode='lines', name='y=x', line=dict(dash='dash')))
    fig.update_xaxes(title_text="True values")
    fig.update_yaxes(title_text="Predicted values")
    fig.update_layout(title=f"{model_name} - True vs Predicted values scatter plot (log variance)")
    
    fig.show()

