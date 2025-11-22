-- Drop tables in reverse order of dependency to avoid errors
DROP TABLE IF EXISTS profiles;
DROP TABLE IF EXISTS users;

-- Users table for authentication
CREATE TABLE users (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  full_name TEXT NOT NULL,
  email TEXT UNIQUE NOT NULL,
  password TEXT NOT NULL,
  user_type TEXT NOT NULL CHECK(user_type IN ('candidate', 'hr')),
  -- Add the new column for company name
  company_name TEXT 
);

-- Profiles table to store detailed candidate information
CREATE TABLE profiles (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending_review' CHECK(status IN ('pending_review', 'verified', 'rejected')),
  full_name TEXT,
  about TEXT,
  experiences TEXT,
  educations TEXT,
  skills TEXT,
  projects TEXT,
  licenses TEXT,
  honors TEXT,
  languages TEXT,
  connections INTEGER,
  followers INTEGER,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users (id)
);

