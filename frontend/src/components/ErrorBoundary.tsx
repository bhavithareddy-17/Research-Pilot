import { Component, type ErrorInfo, type ReactNode } from 'react';
import { ErrorBanner } from '@/components/States';

interface Props {
  children: ReactNode;
  fallbackMessage?: string;
  resetKey?: string | number | null;
}

interface State {
  hasError: boolean;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false };

  static getDerivedStateFromError(): State {
    return { hasError: true };
  }

  componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Intentionally suppress noisy console dumps of document payloads.
  }

  componentDidUpdate(prevProps: Props): void {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false });
    }
  }

  render(): ReactNode {
    if (this.state.hasError) {
      return (
        <div className="p-4">
          <ErrorBanner
            message={this.props.fallbackMessage ?? 'Something went wrong while rendering this view.'}
            onRetry={() => this.setState({ hasError: false })}
          />
        </div>
      );
    }
    return this.props.children;
  }
}
