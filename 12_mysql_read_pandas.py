
# Import libraries
import pandas as pd
from sqlalchemy import create_engine, URL
from getpass import getpass
from sqlalchemy.exc import SQLAlchemyError


# Database configuration
DB_HOST = "localhost"
DB_USER = "ml_reader"
DB_NAME = "ml_capstone"
TABLE_NAME = "telco_customers_final"


# Create database connection
engine = None

try:
    # Get MySQL password securely
    password = getpass("Enter MySQL ml_reader password: ")

    print("\nConnecting to MySQL...")

    # Create connection URL
    connection_url = URL.create(
        drivername="mysql+mysqlconnector",
        username=DB_USER,
        password=password,
        host=DB_HOST,
        database=DB_NAME
    )

    # Create SQLAlchemy engine
    engine = create_engine(
        connection_url,
        pool_pre_ping=True,
        connect_args={"connection_timeout": 10}
    )

    # Test database connection
    with engine.connect() as connection:
        print("MySQL connection established successfully!")

    # SQL query
    query = f"SELECT * FROM {TABLE_NAME}"

    # Read data into Pandas DataFrame
    df = pd.read_sql(query, engine)

    # Display dataset information
    print("\nData loaded successfully!")

    print("\nDataset dimensions:")
    print("Number of rows:", df.shape[0])
    print("Number of columns:", df.shape[1])
    print("Dataset shape:", df.shape)

    # Display column names
    print("\nColumn names:")
    print(df.columns.tolist())

    # Display first five rows
    print("\nFirst 5 rows:")
    print(df.head())

    # Display dataset information
    print("\nDataset information:")
    df.info()

    # Check missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # Verify dataset record count
    print("\nTotal records:", len(df))

    print("\nMySQL data reading completed successfully!")

except SQLAlchemyError as error:
    print("\nDatabase Error:", error)

except Exception as error:
    print("\nUnexpected Error:", error)

finally:
    # Close database engine
    if engine is not None:
        engine.dispose()
        print("\nDatabase connection closed.")
