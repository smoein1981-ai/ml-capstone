-- بررسی نسخه MySQL
SELECT VERSION();

-- نمایش دیتابیس‌های موجود
SHOW DATABASES;

-- ایجاد دیتابیس پروژه
CREATE DATABASE IF NOT EXISTS ml_capstone;

-- انتخاب دیتابیس پروژه
USE ml_capstone;

-- تأیید ایجاد دیتابیسcustomers
SELECT DATABASE();
SELECT COUNT(*) AS total_customers
FROM ml_capstone.customers;