import { Component, type ErrorInfo, type ReactNode } from 'react';

interface Props {
  children: ReactNode;
}

interface State {
  error: Error | null;
}

/**
 * Last line of defence against render-time crashes (for example a malformed dataset
 * value reaching a component). Without it React unmounts the whole tree and the window
 * turns blank; with it the user sees the error and can reload the UI.
 */
export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Unhandled UI error', error, info.componentStack);
  }

  private handleReload = () => {
    this.setState({ error: null });
    window.location.reload();
  };

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <div
        role="alert"
        style={{
          padding: 32,
          maxWidth: 720,
          margin: '64px auto',
          fontFamily: 'system-ui, sans-serif',
        }}
      >
        <h1 style={{ fontSize: 20, marginBottom: 12 }}>Something went wrong</h1>
        <p style={{ marginBottom: 12, opacity: 0.8 }}>
          The interface hit an unexpected error. Your files on disk were not changed by this
          error. Reload the interface to continue.
        </p>
        <pre
          style={{
            whiteSpace: 'pre-wrap',
            wordBreak: 'break-word',
            padding: 12,
            borderRadius: 8,
            background: 'rgba(127,127,127,0.12)',
            fontSize: 12,
            maxHeight: 240,
            overflow: 'auto',
          }}
        >
          {String(error.message || error)}
        </pre>
        <button
          type="button"
          onClick={this.handleReload}
          style={{ marginTop: 16, padding: '8px 16px', borderRadius: 8, cursor: 'pointer' }}
        >
          Reload interface
        </button>
      </div>
    );
  }
}
