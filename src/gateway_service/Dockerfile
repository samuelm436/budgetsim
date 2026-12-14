FROM node:22-bookworm-slim

WORKDIR /app

COPY package.json package-lock.json* tsconfig.json ./
RUN npm install

COPY src ./src
COPY public ./public
RUN npm run build

EXPOSE 3000

CMD ["npm", "start"]
