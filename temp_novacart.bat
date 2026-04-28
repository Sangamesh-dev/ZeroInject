@echo off 
cd frontend-business 
if not exist node_modules\ call npm install 
npm run dev -- --port 5173 
pause 
