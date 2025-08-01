import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor        # Added for Decision Tree
from sklearn.ensemble import RandomForestRegressor    # Added for Random Forest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score                 # Added for R-squared calculation
from tkinter import messagebox
import tkinter as tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ---------------------- Data Loading and Cleaning ----------------------

# Load dataset
try:
    car_dataset = pd.read_csv("C:\\Users\\Aayan\\Downloads\\car data.csv")
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Dataset file not found. Please check the file path.")
    exit()

# Inspect dataset
print("\nFirst 5 rows of the dataset:")
print(car_dataset.head())
print("\nData types:")
print(car_dataset.dtypes)
print("\nUnique values in 'Owner':", car_dataset['Owner'].unique())

# Handle 'Owner' column
# Remove rows with invalid 'Owner' entries (if they exist)
invalid_owner = car_dataset[~car_dataset['Owner'].apply(lambda x: isinstance(x, (int, float)))]
if not invalid_owner.empty:
    print("\nRemoving rows with invalid 'Owner' entries:")
    print(invalid_owner)
    car_dataset = car_dataset[pd.to_numeric(car_dataset['Owner'], errors='coerce').notnull()]
    car_dataset['Owner'] = car_dataset['Owner'].astype(int)
    print("Rows with invalid 'Owner' removed.")

# Encoding other categorical features
car_dataset.replace({'Fuel_Type': {'Petrol': 0, 'Diesel': 1, 'CNG': 2}}, inplace=True)
car_dataset.replace({'Seller_Type': {'Dealer': 0, 'Individual': 1}}, inplace=True)
car_dataset.replace({'Transmission': {'Manual': 0, 'Automatic': 1}}, inplace=True)

# Verify all categorical columns are encoded
print("\nData types after encoding categorical features:")
print(car_dataset.dtypes)

# ---------------------- Feature Selection and Splitting ----------------------

# Define features (X) and target (Y)
X = car_dataset.drop(['Car_Name', 'Selling_Price'], axis=1)
Y = car_dataset['Selling_Price']

# Check for non-numeric columns
non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
if non_numeric_cols:
    print(f"\nNon-numeric columns in features: {non_numeric_cols}")
    # Remove non-numeric columns
    X = X.drop(non_numeric_cols, axis=1)
    print(f"Removed non-numeric columns: {non_numeric_cols}")
else:
    print("\nAll feature columns are numeric.")

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)
print("\nData split into training and testing sets.")

# ---------------------- Model Training ----------------------

# Initialize models
lin_reg_model = LinearRegression()
decision_tree_model = DecisionTreeRegressor(max_depth=10, random_state=42)      # Initialized Decision Tree with max_depth
random_forest_model = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42)  # Initialized Random Forest with tuned parameters

# Train Linear Regression model
lin_reg_model.fit(X_train, Y_train)
print("Linear Regression model trained successfully.")

# Train Decision Tree Regressor
decision_tree_model.fit(X_train, Y_train)
print("Decision Tree Regressor trained successfully.")

# Train Random Forest Regressor
random_forest_model.fit(X_train, Y_train)
print("Random Forest Regressor trained successfully.")

# Predict and calculate R-squared for Linear Regression
Y_pred_lin = lin_reg_model.predict(X_test)
r2_lin = r2_score(Y_test, Y_pred_lin)
print(f"\nLinear Regression R-squared: {r2_lin:.4f}")

# Predict and calculate R-squared for Decision Tree
Y_pred_tree = decision_tree_model.predict(X_test)
r2_tree = r2_score(Y_test, Y_pred_tree)
print(f"Decision Tree Regressor R-squared: {r2_tree:.4f}")

# Predict and calculate R-squared for Random Forest
Y_pred_rf = random_forest_model.predict(X_test)
r2_rf = r2_score(Y_test, Y_pred_rf)
print(f"Random Forest Regressor R-squared: {r2_rf:.4f}")

# ---------------------- GUI Development ----------------------

def predict_price():
    try:
        # Fetching inputs
        year_input = year_entry.get().strip()  # Added .strip() to remove leading/trailing spaces
        present_price_input = present_price_entry.get().replace(',', '').strip()  # Removed .replace('.', '')
        kms_driven_input = kms_driven_entry.get().replace(',', '').replace('km', '').strip()
        owner_input = owner_var.get()

        # Input Validation
        if not year_input.isdigit():
            raise ValueError("Year must be a valid integer.")
        year = int(year_input)

        try:
            # Present Price is entered in INR, convert to Lakhs
            present_price = float(present_price_input) / 100000  # Convert to Lakhs
        except ValueError:
            raise ValueError("Present Price must be a valid number.")

        if not kms_driven_input.isdigit():
            raise ValueError("Kms Driven must be a valid integer.")
        kms_driven = int(kms_driven_input)

        try:
            owner = int(owner_input)
            if owner < 0 or owner > 4:
                raise ValueError
        except ValueError:
            raise ValueError("Owner must be an integer between 0 and 4.")

        fuel_type = fuel_type_var.get()
        seller_type = seller_type_var.get()
        transmission = transmission_var.get()

        # Debug print statements
        print(f"\nUser Inputs:")
        print(f"Year: {year}")
        print(f"Present Price: {present_price} Lakhs")
        print(f"Kms Driven: {kms_driven}")
        print(f"Owner: {owner}")
        print(f"Fuel Type: {fuel_type}")
        print(f"Seller Type: {seller_type}")
        print(f"Transmission: {transmission}")

        # Data validation
        if year < 1950:
            raise ValueError("Year must be greater than 1950.")
        if present_price <= 0:
            raise ValueError("Present Price must be greater than 0.")
        if kms_driven < 0:
            raise ValueError("Kms Driven must be non-negative.")

        # Encoding categorical inputs
        fuel_type_mapping = {'Petrol': 0, 'Diesel': 1, 'CNG': 2}
        seller_type_mapping = {'Dealer': 0, 'Individual': 1}
        transmission_mapping = {'Manual': 0, 'Automatic': 1}

        if fuel_type not in fuel_type_mapping:
            raise ValueError(f"Invalid Fuel Type: {fuel_type}")
        fuel_type_encoded = fuel_type_mapping[fuel_type]

        if seller_type not in seller_type_mapping:
            raise ValueError(f"Invalid Seller Type: {seller_type}")
        seller_type_encoded = seller_type_mapping[seller_type]

        if transmission not in transmission_mapping:
            raise ValueError(f"Invalid Transmission Type: {transmission}")
        transmission_encoded = transmission_mapping[transmission]

        # Debug print encoded values
        print(f"\nEncoded Inputs:")
        print(f"Fuel Type (Encoded): {fuel_type_encoded}")
        print(f"Seller Type (Encoded): {seller_type_encoded}")
        print(f"Transmission (Encoded): {transmission_encoded}")
        print(f"Owner (Encoded): {owner}")

        # Prepare data for model
        input_data = pd.DataFrame({
            'Year': [year],
            'Present_Price': [present_price],
            'Kms_Driven': [kms_driven],
            'Fuel_Type': [fuel_type_encoded],
            'Seller_Type': [seller_type_encoded],
            'Transmission': [transmission_encoded],
            'Owner': [owner]
        })

        # Ensure the input data matches the training data columns
        missing_cols = set(X_train.columns) - set(input_data.columns)
        for col in missing_cols:
            input_data[col] = 0  # Assign default value or handle appropriately

        # Reorder columns to match training data
        input_data = input_data[X_train.columns]
        print("\nInput Data for Prediction:")
        print(input_data)

        # Prediction using Linear Regression
        predicted_price_lin = lin_reg_model.predict(input_data)[0]
        # Prediction using Decision Tree
        predicted_price_tree = decision_tree_model.predict(input_data)[0]
        # Prediction using Random Forest
        predicted_price_rf = random_forest_model.predict(input_data)[0]

        # Display predictions (Convert back to INR by multiplying by 100,000)
        prediction_text = (
            f"Linear Regression Prediction: {predicted_price_lin * 100000:.2f} INR\n"
            f"Decision Tree Prediction: {predicted_price_tree * 100000:.2f} INR\n"
            f"Random Forest Prediction: {predicted_price_rf * 100000:.2f} INR"
        )
        print(f"\nPredicted Prices:\n{prediction_text}")
        messagebox.showinfo("Predicted Price", prediction_text)

    except ValueError as ve:
        # Output specific error messages
        print(f"\nValidation Error: {ve}")
        messagebox.showerror("Input Error", f"Validation Error: {ve}")
    except Exception as e:
        # General exception for any other errors
        print(f"\nUnexpected Error: {e}")
        messagebox.showerror("Error", f"An unexpected error occurred: {e}")

def show_cluster_analysis():
    # Create a new window
    cluster_window = tk.Toplevel(root)
    cluster_window.title("Cluster Analysis")
    cluster_window.geometry("800x600")

    # Perform KMeans Clustering
    cluster_data = car_dataset[['Present_Price', 'Kms_Driven', 'Fuel_Type', 'Year']]
    kmeans = KMeans(n_clusters=3, random_state=42)
    kmeans.fit(cluster_data)
    car_dataset['Cluster'] = kmeans.labels_

    # Create a matplotlib figure
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(x=car_dataset['Present_Price'], y=car_dataset['Selling_Price'],
                    hue=car_dataset['Cluster'], palette='viridis', ax=ax)
    ax.set_title('Clusters based on Present Price and Selling Price')
    ax.set_xlabel('Present Price (Lakhs)')
    ax.set_ylabel('Selling Price (Lakhs)')

    # Embed the plot in Tkinter window
    canvas = FigureCanvasTkAgg(fig, master=cluster_window)
    canvas.draw()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

def show_pca_analysis():
    # Create a new window
    pca_window = tk.Toplevel(root)
    pca_window.title("PCA Analysis")
    pca_window.geometry("800x600")

    # Perform PCA
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(car_dataset[['Present_Price', 'Kms_Driven', 'Year']])

    pca = PCA(n_components=2)
    principal_components = pca.fit_transform(scaled_data)
    pca_df = pd.DataFrame(data=principal_components, columns=['PC1', 'PC2'])
    pca_df['Selling_Price'] = car_dataset['Selling_Price']

    # Create a matplotlib figure
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(pca_df['PC1'], pca_df['PC2'], c=pca_df['Selling_Price'], cmap='coolwarm')
    ax.set_title('PCA of Car Features (2 Components)')
    ax.set_xlabel('Principal Component 1')
    ax.set_ylabel('Principal Component 2')
    fig.colorbar(scatter, ax=ax, label='Selling Price (Lakhs)')

    # Embed the plot in Tkinter window
    canvas = FigureCanvasTkAgg(fig, master=pca_window)
    canvas.draw()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

def show_scatter_plots():
    # Create a new window
    scatter_window = tk.Toplevel(root)
    scatter_window.title("Scatter Plots")
    scatter_window.geometry("1200x800")

    # Present Price vs. Selling Price
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    sns.scatterplot(x=car_dataset['Present_Price'], y=car_dataset['Selling_Price'], ax=ax1)
    ax1.set_title('Present Price vs. Selling Price')
    ax1.set_xlabel('Present Price (Lakhs)')
    ax1.set_ylabel('Selling Price (Lakhs)')

    # Kms Driven vs. Selling Price
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.scatterplot(x=car_dataset['Kms_Driven'], y=car_dataset['Selling_Price'], ax=ax2)
    ax2.set_title('Kms Driven vs. Selling Price')
    ax2.set_xlabel('Kms Driven')
    ax2.set_ylabel('Selling Price (Lakhs)')

    # Embed all plots in the Tkinter window using a grid
    canvas1 = FigureCanvasTkAgg(fig1, master=scatter_window)
    canvas1.draw()
    canvas1.get_tk_widget().grid(row=0, column=0, padx=10, pady=10)

    canvas2 = FigureCanvasTkAgg(fig2, master=scatter_window)
    canvas2.draw()
    canvas2.get_tk_widget().grid(row=0, column=1, padx=10, pady=10)

def show_histogram():
    # Create a new window
    hist_window = tk.Toplevel(root)
    hist_window.title("Selling Price Distribution")
    hist_window.geometry("800x600")

    # Create a matplotlib figure
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(car_dataset['Selling_Price'], bins=20, kde=True, ax=ax)
    ax.set_title('Distribution of Selling Prices')
    ax.set_xlabel('Selling Price (Lakhs)')
    ax.set_ylabel('Frequency')

    # Embed the plot in Tkinter window
    canvas = FigureCanvasTkAgg(fig, master=hist_window)
    canvas.draw()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

def show_model_performance():
    # Create a new window
    performance_window = tk.Toplevel(root)
    performance_window.title("Model Performance")
    performance_window.geometry("400x300")
    performance_window.configure(bg='lightyellow')

    # Display R-squared values
    tk.Label(performance_window, text="Model Performance (R-squared)", bg='lightyellow', font=('Arial', 14, 'bold')).pack(pady=20)

    tk.Label(performance_window, text=f"Linear Regression: {r2_lin:.4f}", bg='lightyellow', font=('Arial', 12)).pack(pady=10)
    tk.Label(performance_window, text=f"Decision Tree: {r2_tree:.4f}", bg='lightyellow', font=('Arial', 12)).pack(pady=10)
    tk.Label(performance_window, text=f"Random Forest: {r2_rf:.4f}", bg='lightyellow', font=('Arial', 12)).pack(pady=10)

# GUI Setup
root = tk.Tk()
root.title("Car Price Prediction")
root.geometry("700x1000")  # Increased window size
root.configure(bg='lightblue')

# Use a canvas and scrollbar to make the GUI scrollable if needed
canvas = tk.Canvas(root, bg='lightblue')
scrollbar = tk.Scrollbar(root, orient="vertical", command=canvas.yview)
scrollable_frame = tk.Frame(canvas, bg='lightblue')

scrollable_frame.bind(
    "<Configure>",
    lambda e: canvas.configure(
        scrollregion=canvas.bbox("all")
    )
)

canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)

canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")

# Labels and input fields within scrollable_frame
input_frame = tk.Frame(scrollable_frame, bg='lightblue')
input_frame.pack(pady=20, padx=20, fill='x')

# Year
tk.Label(input_frame, text="Year", bg='lightblue', font=('Arial', 12)).grid(row=0, column=0, sticky='w', pady=5)
year_entry = tk.Entry(input_frame, font=('Arial', 12))
year_entry.grid(row=0, column=1, pady=5, sticky='ew')

# Present Price
tk.Label(input_frame, text="Present Price (in INR)", bg='lightblue', font=('Arial', 12)).grid(row=1, column=0, sticky='w', pady=5)
present_price_entry = tk.Entry(input_frame, font=('Arial', 12))
present_price_entry.grid(row=1, column=1, pady=5, sticky='ew')

# Kms Driven
tk.Label(input_frame, text="Kms Driven", bg='lightblue', font=('Arial', 12)).grid(row=2, column=0, sticky='w', pady=5)
kms_driven_entry = tk.Entry(input_frame, font=('Arial', 12))
kms_driven_entry.grid(row=2, column=1, pady=5, sticky='ew')

# Number of Owners
tk.Label(input_frame, text="Number of Owners", bg='lightblue', font=('Arial', 12)).grid(row=3, column=0, sticky='w', pady=5)
owner_var = tk.StringVar(value='0')
owner_frame = tk.Frame(input_frame, bg='lightblue')
owner_frame.grid(row=3, column=1, pady=5, sticky='w')
# Assuming owners can be 0 (First Owner) to 4
for i in range(0, 5):
    tk.Radiobutton(owner_frame, text=str(i), variable=owner_var, value=str(i), bg='lightblue', font=('Arial', 10)).pack(side=tk.LEFT, padx=2)

# Fuel Type options
tk.Label(input_frame, text="Fuel Type", bg='lightblue', font=('Arial', 12)).grid(row=4, column=0, sticky='w', pady=5)
fuel_type_var = tk.StringVar(value='Petrol')
fuel_frame = tk.Frame(input_frame, bg='lightblue')
fuel_frame.grid(row=4, column=1, pady=5, sticky='w')
tk.Radiobutton(fuel_frame, text='Petrol', variable=fuel_type_var, value='Petrol', bg='lightblue', font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
tk.Radiobutton(fuel_frame, text='Diesel', variable=fuel_type_var, value='Diesel', bg='lightblue', font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
tk.Radiobutton(fuel_frame, text='CNG', variable=fuel_type_var, value='CNG', bg='lightblue', font=('Arial', 10)).pack(side=tk.LEFT, padx=5)

# Seller Type options
tk.Label(input_frame, text="Seller Type", bg='lightblue', font=('Arial', 12)).grid(row=5, column=0, sticky='w', pady=5)
seller_type_var = tk.StringVar(value='Dealer')
seller_frame = tk.Frame(input_frame, bg='lightblue')
seller_frame.grid(row=5, column=1, pady=5, sticky='w')
tk.Radiobutton(seller_frame, text='Dealer', variable=seller_type_var, value='Dealer', bg='lightblue', font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
tk.Radiobutton(seller_frame, text='Individual', variable=seller_type_var, value='Individual', bg='lightblue', font=('Arial', 10)).pack(side=tk.LEFT, padx=5)

# Transmission options
tk.Label(input_frame, text="Transmission", bg='lightblue', font=('Arial', 12)).grid(row=6, column=0, sticky='w', pady=5)
transmission_var = tk.StringVar(value='Manual')
transmission_frame = tk.Frame(input_frame, bg='lightblue')
transmission_frame.grid(row=6, column=1, pady=5, sticky='w')
tk.Radiobutton(transmission_frame, text='Manual', variable=transmission_var, value='Manual', bg='lightblue', font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
tk.Radiobutton(transmission_frame, text='Automatic', variable=transmission_var, value='Automatic', bg='lightblue', font=('Arial', 10)).pack(side=tk.LEFT, padx=5)

# Make the second column expand to fill available space
input_frame.columnconfigure(1, weight=1)

# Predict Button
predict_button = tk.Button(scrollable_frame, text="Predict Price", command=predict_price, bg='blue', fg='white', font=('Arial', 12, 'bold'), width=20)
predict_button.pack(pady=20)

# Add a Frame for Analysis Buttons
analysis_frame = tk.Frame(scrollable_frame, bg='lightblue')
analysis_frame.pack(pady=10, padx=20)

# Cluster Analysis Button
cluster_button = tk.Button(analysis_frame, text="Cluster Analysis", command=show_cluster_analysis, bg='green', fg='white', font=('Arial', 10, 'bold'), width=18)
cluster_button.grid(row=0, column=0, padx=10, pady=5)

# PCA Analysis Button
pca_button = tk.Button(analysis_frame, text="PCA Analysis", command=show_pca_analysis, bg='green', fg='white', font=('Arial', 10, 'bold'), width=18)
pca_button.grid(row=0, column=1, padx=10, pady=5)

# Scatter Plots Button
scatter_button = tk.Button(analysis_frame, text="Scatter Plots", command=show_scatter_plots, bg='green', fg='white', font=('Arial', 10, 'bold'), width=18)
scatter_button.grid(row=1, column=0, padx=10, pady=5)

# Histogram Button
hist_button = tk.Button(analysis_frame, text="Selling Price Distribution", command=show_histogram, bg='green', fg='white', font=('Arial', 10, 'bold'), width=18)
hist_button.grid(row=1, column=1, padx=10, pady=5)

# Model Performance Button
performance_button = tk.Button(scrollable_frame, text="View Model Performance", command=show_model_performance, bg='purple', fg='white', font=('Arial', 12, 'bold'), width=25)
performance_button.pack(pady=20)

# Start the GUI
root.mainloop()
