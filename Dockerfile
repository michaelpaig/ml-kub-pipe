FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ml-kub-pipe/ .

# 6. Expose the port Flask will run on
EXPOSE 5000

# 7. Set the command to run your Flask app
CMD ["python", "app.py"]