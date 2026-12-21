FROM nginx:alpine
COPY index.html /usr/share/nginx/html/index.html
COPY media /usr/share/nginx/html/media
COPY ["Phone Reels.ipynb", "/usr/share/nginx/html/Phone Reels.ipynb"]
EXPOSE 80
