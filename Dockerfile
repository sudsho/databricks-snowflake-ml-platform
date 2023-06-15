# Dev container for databricks-connect + snowpark work.
# Not deployed to production. Production training runs on Databricks Runtime.

FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
      openjdk-11-jre-headless \
      curl \
      git \
      make \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
ENV PATH=$JAVA_HOME/bin:$PATH

WORKDIR /workspace

COPY requirements.txt /workspace/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY . /workspace

CMD ["bash"]
