import { nextReconnectDelayMs } from "./state.js";

const DEFAULT_HEARTBEAT_MS = 25000;
const DEFAULT_PONG_TIMEOUT_MS = 10000;

export function buildWebSocketUrl(locationObj = window.location) {
  const protocol = locationObj.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${locationObj.host}/ws`;
}

export class ResilientWebSocketClient {
  constructor({
    url = null,
    onConnect = null,
    onDisconnect = null,
    onReconnecting = null,
    onMessage = null,
    heartbeatMs = DEFAULT_HEARTBEAT_MS,
    pongTimeoutMs = DEFAULT_PONG_TIMEOUT_MS,
  } = {}) {
    this._url = url;
    this._onConnect = onConnect;
    this._onDisconnect = onDisconnect;
    this._onReconnecting = onReconnecting;
    this._onMessage = onMessage;
    this._heartbeatMs = heartbeatMs;
    this._pongTimeoutMs = pongTimeoutMs;

    this._socket = null;
    this._closedByUser = false;
    this._attempt = 0;
    this._hasConnectedOnce = false;
    this._reconnectTimer = null;
    this._heartbeatTimer = null;
    this._pongTimer = null;
  }

  isConnected() {
    return Boolean(this._socket && this._socket.readyState === WebSocket.OPEN);
  }

  connect() {
    this._closedByUser = false;
    this._clearReconnectTimer();
    this._openSocket();
  }

  disconnect() {
    this._closedByUser = true;
    this._clearReconnectTimer();
    this._stopHeartbeat();
    if (this._socket) {
      const sock = this._socket;
      this._socket = null;
      try {
        sock.close(1000, "Client closing");
      } catch {
        // Socket may already be closed.
      }
    }
  }

  _openSocket() {
    const targetUrl = this._url || buildWebSocketUrl();
    let socket;
    try {
      socket = new WebSocket(targetUrl);
    } catch {
      this._scheduleReconnect();
      return;
    }

    this._socket = socket;

    socket.addEventListener("open", () => {
      if (this._socket !== socket) {
        return;
      }
      const isReconnect = this._hasConnectedOnce;
      this._hasConnectedOnce = true;
      this._attempt = 0;
      this._startHeartbeat();
      if (this._onConnect) {
        this._onConnect({ isReconnect });
      }
    });

    socket.addEventListener("message", (event) => {
      if (this._socket !== socket) {
        return;
      }
      let payload;
      try {
        payload = JSON.parse(event.data);
      } catch {
        return;
      }

      if (payload && payload.type === "pong") {
        this._clearPongTimer();
        return;
      }

      if (this._onMessage) {
        this._onMessage(payload);
      }
    });

    socket.addEventListener("close", () => {
      if (this._socket !== socket) {
        return;
      }
      this._socket = null;
      this._stopHeartbeat();

      if (this._closedByUser) {
        if (this._onDisconnect) {
          this._onDisconnect({ permanent: true });
        }
        return;
      }

      this._scheduleReconnect();
    });

    socket.addEventListener("error", () => {
      // Close event handles cleanup and reconnection.
    });
  }

  _scheduleReconnect() {
    this._clearReconnectTimer();
    const delayMs = nextReconnectDelayMs(this._attempt);
    const attemptNumber = this._attempt + 1;
    this._attempt += 1;

    if (this._onReconnecting) {
      this._onReconnecting({ attempt: attemptNumber, delayMs });
    } else if (this._onDisconnect) {
      this._onDisconnect({ permanent: false, attempt: attemptNumber, delayMs });
    }

    this._reconnectTimer = setTimeout(() => {
      this._reconnectTimer = null;
      if (!this._closedByUser) {
        this._openSocket();
      }
    }, delayMs);
  }

  _startHeartbeat() {
    this._stopHeartbeat();
    this._heartbeatTimer = setInterval(() => {
      if (!this.isConnected()) {
        return;
      }
      try {
        this._socket.send(JSON.stringify({ type: "ping" }));
      } catch {
        return;
      }
      this._clearPongTimer();
      this._pongTimer = setTimeout(() => {
        if (this._socket) {
          try {
            this._socket.close(4000, "Heartbeat timeout");
          } catch {
            // Ignore close errors.
          }
        }
      }, this._pongTimeoutMs);
    }, this._heartbeatMs);
  }

  _stopHeartbeat() {
    if (this._heartbeatTimer !== null) {
      clearInterval(this._heartbeatTimer);
      this._heartbeatTimer = null;
    }
    this._clearPongTimer();
  }

  _clearPongTimer() {
    if (this._pongTimer !== null) {
      clearTimeout(this._pongTimer);
      this._pongTimer = null;
    }
  }

  _clearReconnectTimer() {
    if (this._reconnectTimer !== null) {
      clearTimeout(this._reconnectTimer);
      this._reconnectTimer = null;
    }
  }
}
