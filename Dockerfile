# python image + the same package versions used to develop the project
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# train the models while building the image, so the API is ready to use
RUN python model.py

EXPOSE 8080
CMD ["python", "app.py"]
