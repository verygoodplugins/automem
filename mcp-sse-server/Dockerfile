FROM node:22-slim

WORKDIR /app

# Copy package files
COPY package*.json ./

# Install production dependencies, then drop root.
RUN npm ci --omit=dev && chown -R node:node /app

# Copy application code
COPY --chown=node:node server.js oauth.js client-metadata.js upstream.js grants.js ./

USER node

# Railway injects PORT automatically
EXPOSE 8080

CMD ["node", "server.js"]
