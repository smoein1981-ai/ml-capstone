USE ml_capstone;

SELECT COUNT(*) 
FROM telco_customers_final;

SELECT *
FROM telco_customers_final
LIMIT 10;

SELECT Churn, COUNT(*) AS customer_count
FROM telco_customers_final
GROUP BY Churn;