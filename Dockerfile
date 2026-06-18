FROM ubuntu:latest
LABEL authors="p42453"

ENTRYPOINT ["top", "-b"]