FROM nginx:1.27-alpine

RUN rm -f /etc/nginx/conf.d/default.conf
COPY gateway/default.conf /etc/nginx/conf.d/default.conf
COPY web /usr/share/nginx/html

EXPOSE 80
