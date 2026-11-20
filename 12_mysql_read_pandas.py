
import pandas as pd
import mysql.connector
from getpass import getpass

try:
    password = input("Enter MySQL root password: ")
    connection = mysql.connector.connect(
        host="localhost",
        user="root",
        password=password,
        database="ml_capstone"
    )

    query = "SELECT * FROM telco_customers_final"

    df = pd.read_sql(query, connection)

    print("Data loaded successfully!")
    print("Dataset shape:", df.shape)

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nDataset information:")
    print(df.info())

    connection.close()

except mysql.connector.Error as error:
    print("MySQL Error:", error)
