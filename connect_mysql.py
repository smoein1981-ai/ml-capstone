
import pandas as pd
import mysql.connector
from getpass import getpass
from decimal import Decimal

# 1. Read CSV file
file_path = r"D:\ml-capstone\data\telco_churn\Telco-Customer-Churn.csv"

df = pd.read_csv(file_path, dtype=str, keep_default_na=False)

# Remove extra spaces
for column in df.columns:
    df[column] = df[column].str.strip()

print("Dataset shape:", df.shape)
print("Unique customers:", df["customerID"].nunique())

# Check duplicate IDs
if df["customerID"].duplicated().any():
    raise ValueError("Duplicate customer IDs found!")

# 2. Convert numeric columns
df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
df["tenure"] = df["tenure"].astype(int)
df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"])
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
).fillna(0)

print("Blank TotalCharges:", (df["TotalCharges"] == 0).sum())
print("Data preparation completed!")

# 3. Prepare records
columns = [
    "customerID", "gender", "SeniorCitizen", "Partner",
    "Dependents", "tenure", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"
]

records = []

for row in df[columns].to_dict(orient="records"):
    row["SeniorCitizen"] = int(row["SeniorCitizen"])
    row["tenure"] = int(row["tenure"])
    row["MonthlyCharges"] = Decimal(str(row["MonthlyCharges"]))
    row["TotalCharges"] = Decimal(str(row["TotalCharges"]))

    records.append(tuple(row[column] for column in columns))

print("Records prepared:", len(records))

# 4. Connect to MySQL
connection = None
cursor = None

try:
    password = getpass("Enter MySQL root password: ")
    print("Connecting to MySQL...")

    connection = mysql.connector.connect(
        host="localhost",
        user="root",
        password=password,
        database="ml_capstone"
    )

    print("MySQL connection successful!")

    cursor = connection.cursor()

    table_name = "telco_customers_final"

    # Check if table already exists
    cursor.execute("SHOW TABLES LIKE %s", (table_name,))

    if cursor.fetchone():
        raise Exception("Table already exists. No changes were made.")

    # 5. Create new table
    create_table = """
    CREATE TABLE telco_customers_final (
        customerID VARCHAR(20) PRIMARY KEY,
        gender VARCHAR(10),
        SeniorCitizen TINYINT,
        Partner VARCHAR(5),
        Dependents VARCHAR(5),
        tenure INT,
        PhoneService VARCHAR(5),
        MultipleLines VARCHAR(30),
        InternetService VARCHAR(20),
        OnlineSecurity VARCHAR(30),
        OnlineBackup VARCHAR(30),
        DeviceProtection VARCHAR(30),
        TechSupport VARCHAR(30),
        StreamingTV VARCHAR(30),
        StreamingMovies VARCHAR(30),
        Contract VARCHAR(20),
        PaperlessBilling VARCHAR(5),
        PaymentMethod VARCHAR(40),
        MonthlyCharges DECIMAL(10,2),
        TotalCharges DECIMAL(10,2),
        Churn VARCHAR(5)
    )
    """

    cursor.execute(create_table)
    print("Table created successfully!")

    # 6. Insert records
    placeholders = ", ".join(["%s"] * len(columns))

    insert_query = f"""
    INSERT INTO telco_customers_final
    ({", ".join(columns)})
    VALUES ({placeholders})
    """

    cursor.executemany(insert_query, records)

    connection.commit()

    # 7. Verify imported records
    cursor.execute("""
        SELECT COUNT(*), COUNT(DISTINCT customerID)
        FROM telco_customers_final
    """)

    result = cursor.fetchone()

    print("\nImport completed successfully!")
    print("Total rows:", result[0])
    print("Unique customers:", result[1])

except Exception as error:
    if connection is not None and connection.is_connected():
        connection.rollback()

    print("Error:", error)

finally:
    if cursor is not None:
        cursor.close()

    if connection is not None and connection.is_connected():
        connection.close()
        print("MySQL connection closed.")
