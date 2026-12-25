FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Runs without root rights, and keeps the log in a folder that Docker can hold on to.
RUN useradd --create-home app && mkdir /log && chown app /log
USER app
ENV REVIEW_DB=/log/review.db SHOP_DB=/log/shop.db PYTHONDONTWRITEBYTECODE=1
EXPOSE 8000 8501
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
