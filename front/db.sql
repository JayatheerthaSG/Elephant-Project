-- Create database
CREATE DATABASE IF NOT EXISTS elephant_detection;
USE elephant_detection;

-- Drop tables if they exist (in correct order to handle foreign keys)
DROP TABLE IF EXISTS email_notifications;
DROP TABLE IF EXISTS detection_history;
DROP TABLE IF EXISTS users;

-- Users table
CREATE TABLE users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(50) UNIQUE NOT NULL,
    email VARCHAR(100) UNIQUE NOT NULL,
    password VARCHAR(255) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT TRUE,
    last_login TIMESTAMP NULL
);

-- Detection history table
CREATE TABLE detection_history (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    detection_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    image_name VARCHAR(255),
    elephant_count INT NOT NULL,
    confidence_avg DECIMAL(5,2),
    detection_type VARCHAR(20) DEFAULT 'image',
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

-- Email notifications table
CREATE TABLE email_notifications (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    detection_id INT NOT NULL,
    sent_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    status VARCHAR(20) DEFAULT 'sent',
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (detection_id) REFERENCES detection_history(id) ON DELETE CASCADE
);

-- Create indexes for better performance
CREATE INDEX idx_user_detections ON detection_history(user_id, detection_date);
CREATE INDEX idx_user_email ON users(email);
CREATE INDEX idx_notifications_user ON email_notifications(user_id);
CREATE INDEX idx_notifications_detection ON email_notifications(detection_id);



-- Display success message
SELECT 'Database elephant_detection created successfully!' AS Message;
SELECT 'Tables created: users, detection_history, email_notifications' AS Message;

-- Show table structures
DESCRIBE users;
DESCRIBE detection_history;
DESCRIBE email_notifications;

-- Show indexes
SHOW INDEX FROM users;
SHOW INDEX FROM detection_history;
SHOW INDEX FROM email_notifications;