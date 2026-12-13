FROM node:24-alpine AS build
RUN corepack enable
WORKDIR /w
COPY web/package.json web/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY web ./
# GA4 measurement ID; empty = no consent bar, no analytics.
ARG VITE_GA_ID=
RUN pnpm build

FROM nginx:alpine
COPY docker/web/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /w/dist /usr/share/nginx/html
EXPOSE 80
