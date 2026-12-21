# Static site: the guide pages, sample media and the downloadable notebook, served by nginx.
FROM nginx:alpine
COPY index.html /usr/share/nginx/html/
COPY docs /usr/share/nginx/html/docs
COPY media /usr/share/nginx/html/media
COPY phone-reels.ipynb phone-reels-quickstart.md /usr/share/nginx/html/
EXPOSE 80
