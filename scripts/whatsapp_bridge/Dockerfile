FROM node:22-alpine

WORKDIR /bridge
COPY package.json ./
RUN npm install --omit=dev --no-audit --no-fund && npm cache clean --force
COPY index.mjs ./

RUN mkdir -p /auth && chown -R node:node /bridge /auth
USER node

EXPOSE 3000
CMD ["node", "index.mjs"]
